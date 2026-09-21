"""Check a recipe for rules that parse cleanly and then do nothing.

Every failure mode here is silent. The parser accepts the line, the recipe
carries it, the processor skips it, and the run reports success -- so a recipe
that protects nothing is indistinguishable from one that works. The original
instance: twenty-nine header actions in the production recipe named keywords
pydicom does not recognise, thirteen of them carrying real identifiers, and
nothing anywhere said so.

Nine checks, run against **any** recipe a user supplies::

    from deid_lab.recipe.conformance import check_recipe

    report = check_recipe("my_recipe.dicom")
    if report.errors:
        print(report.summary())

Reporting is the default and raising is opt-in (``strict=True``), because the
checks are worth running on a recipe you cannot change -- one inherited from a
collaborating site, say -- and because several findings are only latent. It is
cheap and touches no models, so it belongs at preflight: finding out a recipe
is a no-op should not cost a GLiNER and a PaddleOCR load first.

**Levels.** ``error`` means PHI is at risk now. ``warn`` means a rule is not
doing what it says, but nothing evaluates it yet -- the three continuation
checks are all ``warn`` because ``recipe.rules`` is inert until Phase 6
enables filters. **Phase 6 must promote them to ``error``**: the moment
filters are applied, a rule that lost most of its alternatives starts deciding
which files get processed.
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, List, Optional, Sequence, Set, Tuple, Union

from pydicom.datadict import RepeatersDictionary, tag_for_keyword

from deid_lab.recipe.parser import RecipeParser
from deid_lab.recipe.replacements import implemented_values
from deid_lab.recipe.tag_patterns import compile_tag_pattern
from deid_lab.types import ActionType, FilterType, Recipe

logger = logging.getLogger(__name__)

ERROR = "error"
WARN = "warn"

#: Keywords that legitimately cannot be resolved by ``hasattr``, with the
#: reason each is tolerated. Guarded by its own check, so an entry that stops
#: being true is reported rather than left masking a typo.
KNOWN_UNRESOLVABLE: Set[str] = {
    # Repeating-group tag (60xx,4000). pydicom cannot resolve a repeating
    # group by keyword, so the BLANK is a no-op -- but the pattern
    # ^60.{2}[34]000$ in the same recipe removes it anyway.
    "OverlayComments",
}

#: Tag ids probed to decide whether a REMOVE pattern can match anything.
#: Broad enough that a pattern matching none of these matches nothing real.
_PROBE_TAGS: Tuple[str, ...] = tuple(
    f"{group:04x}{elem:04x}"
    for group in (0x0008, 0x0009, 0x0010, 0x0018, 0x0020, 0x0032, 0x0038,
                  0x0040, 0x0050, 0x200d, 0x5000, 0x5002, 0x6000, 0x6002,
                  0x7fe0)
    for elem in (0x0000, 0x0010, 0x0020, 0x0100, 0x1001, 0x3000, 0x4000)
)


@dataclass(frozen=True)
class Finding:
    """One thing wrong with a recipe."""

    check: str
    level: str
    message: str
    line: Optional[int] = None

    def __str__(self) -> str:
        where = f" (line {self.line})" if self.line else ""
        return f"[{self.level}] {self.check}{where}: {self.message}"


@dataclass(frozen=True)
class ConformanceReport:
    """What :func:`check_recipe` found.

    Deliberately not falsy-when-clean: ``if report:`` reads as "there is a
    report", which there always is. Ask ``report.errors`` or ``report.ok``.
    """

    recipe_path: str
    findings: Tuple[Finding, ...] = ()

    @property
    def errors(self) -> Tuple[Finding, ...]:
        return tuple(f for f in self.findings if f.level == ERROR)

    @property
    def warnings(self) -> Tuple[Finding, ...]:
        return tuple(f for f in self.findings if f.level == WARN)

    @property
    def ok(self) -> bool:
        """True when nothing at all was found -- warnings included."""
        return not self.findings

    def summary(self) -> str:
        name = Path(self.recipe_path).name
        if self.ok:
            return f"{name}: conformance checks passed"
        head = (f"{name}: {len(self.errors)} error(s), "
                f"{len(self.warnings)} warning(s)")
        return "\n".join([head] + [f"  {f}" for f in self.findings])

    def raise_if_errors(self) -> None:
        if self.errors:
            raise RecipeConformanceError(self)

    def log(self) -> None:
        """Send findings to the logger at their own severity.

        WARNING means "the run protected less than you asked", which is
        exactly what every finding here means -- so errors and warnings both
        go out at WARNING rather than one at ERROR, per the logging contract
        in ``logging_config``.
        """
        for finding in self.findings:
            logger.warning("Recipe conformance: %s", finding)


class RecipeConformanceError(ValueError):
    """Raised by ``check_recipe(..., strict=True)`` when there are errors."""

    def __init__(self, report: ConformanceReport):
        self.report = report
        super().__init__(report.summary())


# ─────────────────────────────────────────────────────────── the checks
# Each takes (recipe, lines) and returns findings. `lines` is the raw file,
# because three of the failure modes are invisible after parsing: the parser's
# job is to discard what it cannot read, so the evidence is only in the text.

def _check_header_actions_name_real_tags(recipe: Recipe, lines) -> List[Finding]:
    """A keyword pydicom cannot resolve is skipped by ``hasattr``, silently."""
    return [
        Finding(
            "unresolvable-tag", ERROR,
            f"{a.action_type.value.upper()} {a.tag_name} names a keyword "
            f"pydicom cannot resolve, so it does nothing",
        )
        for a in recipe.header_actions
        if tag_for_keyword(a.tag_name) is None
        and a.tag_name not in KNOWN_UNRESOLVABLE
    ]


def _check_tolerated_keywords_are_still_unresolvable(recipe, lines) -> List[Finding]:
    """Guard the allow-list itself, so it cannot start hiding real typos."""
    findings = []
    named = {a.tag_name for a in recipe.header_actions}
    for tolerated in sorted(KNOWN_UNRESOLVABLE & named):
        if tag_for_keyword(tolerated) is not None:
            findings.append(Finding(
                "stale-allowlist", WARN,
                f"{tolerated} now resolves; drop it from KNOWN_UNRESOLVABLE",
            ))
        elif not any(e[4] == tolerated for e in RepeatersDictionary.values()):
            findings.append(Finding(
                "stale-allowlist", ERROR,
                f"{tolerated} is tolerated but is not a repeating-group tag "
                f"-- most likely a typo being masked",
            ))
    return findings


def _check_remove_patterns_compile(recipe: Recipe, lines) -> List[Finding]:
    """A malformed pattern is caught at runtime and protects nothing."""
    findings = []
    for removal in recipe.regex_removals:
        try:
            compile_tag_pattern(removal.pattern)
        except re.error as exc:
            findings.append(Finding(
                "bad-remove-pattern", ERROR,
                f"REMOVE {removal.pattern!r} does not compile: {exc}",
            ))
    return findings


def _check_remove_patterns_can_match(recipe: Recipe, lines) -> List[Finding]:
    """Matching is ``fullmatch``, so a prefix-style pattern matches nothing.

    Probed rather than reasoned about: a pattern that matches none of a broad
    tag sample matches nothing real either.
    """
    findings = []
    for removal in recipe.regex_removals:
        try:
            matcher = compile_tag_pattern(removal.pattern)
        except re.error:
            continue  # already reported by the compile check
        if not any(matcher.fullmatch(t) for t in _PROBE_TAGS):
            findings.append(Finding(
                "dead-remove-pattern", ERROR,
                f"REMOVE {removal.pattern!r} matches no tag under fullmatch "
                f"-- rewrite it as a gggg,eeee tag spec",
            ))
    return findings


def _check_replace_values_are_implemented(recipe: Recipe, lines) -> List[Finding]:
    """An unregistered REPLACE value leaves the tag untouched."""
    known = implemented_values()
    return [
        Finding(
            "unimplemented-replace", ERROR,
            f"REPLACE {a.tag_name} {a.value} has no implementation, so the "
            f"tag keeps its value. Implemented: {', '.join(sorted(known))}",
        )
        for a in recipe.header_actions
        if a.action_type == ActionType.REPLACE and a.value not in known
    ]


def _check_filter_markers_name_a_valid_list(recipe: Recipe, lines) -> List[Finding]:
    """A typo'd ``%filter`` name costs the whole section, warn-and-skip."""
    valid = {f.value for f in FilterType}
    findings = []
    for lineno, line in enumerate(lines, start=1):
        stripped = line.strip()
        if not stripped.startswith("%filter"):
            continue
        parts = stripped.split()
        if len(parts) < 2 or parts[1].lower() not in valid:
            findings.append(Finding(
                "bad-filter-marker", ERROR,
                f"{stripped!r} names no valid list "
                f"({', '.join(sorted(valid))}); this section is ignored",
                line=lineno,
            ))
    return findings


def _check_rules_have_predicates(recipe: Recipe, lines) -> List[Finding]:
    """A predicate-less LABEL matches every file.

    ``RuleEngine.evaluate_dataset`` ends ``return len(rule.predicates) == 0``,
    so a rule whose predicates all failed to parse becomes a universal match.
    """
    return [
        Finding(
            "universal-rule", ERROR,
            f"LABEL {r.label!r} has no predicates and would match every file",
        )
        for r in recipe.rules if not r.predicates
    ]


def _check_no_discarded_continuations(recipe: Recipe, lines) -> List[Finding]:
    """Lines the parser reads and throws away.

    Two forms, both silent:

    ``|| <predicate>`` on its own line hits ``elif stripped.startswith("||"):
    pass`` -- accepted, discarded, no warning. The production recipe's
    ``Burned In Annotation`` rule loses seven of its nine alternatives this
    way, including ``contains BurnedInAnnotation YES``, which is the tag that
    exists to say "this image has text burned into it".

    ``+ <predicate>`` with nothing before it needs ``predicates`` to be
    non-empty (``if comp and predicates``), so an orphan ``+`` is dropped. One
    instance, ``LABEL EPIQ_7G``, lost *both* its predicates that way and
    became a universal match -- fixed in 01b72a4.
    """
    findings = []
    seen_predicate_in_rule = False
    for lineno, line in enumerate(lines, start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped.startswith("%"):
            seen_predicate_in_rule = False
        elif stripped.startswith("LABEL"):
            seen_predicate_in_rule = False
        elif stripped.startswith("||"):
            findings.append(Finding(
                "discarded-continuation", WARN,
                f"{stripped!r} is silently discarded -- the parser has no OR "
                f"support, so this alternative never applies",
                line=lineno,
            ))
        elif stripped.startswith("+"):
            if not seen_predicate_in_rule:
                findings.append(Finding(
                    "orphan-continuation", WARN,
                    f"{stripped!r} continues a predicate that does not exist, "
                    f"so it is discarded",
                    line=lineno,
                ))
        elif any(stripped.startswith(op) for op in
                 ("contains", "missing", "empty", "equals")):
            seen_predicate_in_rule = True
    return findings


def _check_no_predicate_swallowed_an_or(recipe: Recipe, lines) -> List[Finding]:
    """``contains X a || contains Y b`` makes ``||`` part of the value.

    ``_parse_predicate``'s ``contains`` branch captures ``(.+)`` to end of
    line, so everything after the first value -- including the ``||`` and the
    second predicate -- becomes one literal string to match against. It can
    never match, and because these arrive via ``+`` (AND), the whole group is
    unsatisfiable and the rule matches nothing.
    """
    return [
        Finding(
            "or-swallowed-into-value", WARN,
            f"LABEL {rule.label!r}: {p.operator} {p.tag_name} value "
            f"{p.value!r} contains '||', so it is one literal string and "
            f"cannot match; split it into separate predicates",
        )
        for rule in recipe.rules
        for group in rule.predicates
        for p in group
        if p.value and "||" in p.value
    ]


def _check_no_dropped_or_alternative(recipe: Recipe, lines) -> List[Finding]:
    """``missing X || empty X`` keeps only the ``missing`` half.

    ``_parse_predicate`` matches the ``|| empty ...`` tail and then does not
    capture it, so the alternative is accepted and dropped. Narrower than
    written rather than broken, which is why it is easy to miss: a tag that is
    present but empty stops matching.
    """
    findings = []
    for lineno, line in enumerate(lines, start=1):
        stripped = line.strip()
        if stripped.startswith("missing") and "||" in stripped:
            findings.append(Finding(
                "dropped-or-alternative", WARN,
                f"{stripped!r}: only the 'missing' half is kept, so a tag "
                f"that is present but empty no longer matches",
                line=lineno,
            ))
    return findings


CHECKS: Tuple[Callable[[Recipe, Sequence[str]], List[Finding]], ...] = (
    _check_header_actions_name_real_tags,
    _check_tolerated_keywords_are_still_unresolvable,
    _check_remove_patterns_compile,
    _check_remove_patterns_can_match,
    _check_replace_values_are_implemented,
    _check_filter_markers_name_a_valid_list,
    _check_rules_have_predicates,
    _check_no_discarded_continuations,
    _check_no_predicate_swallowed_an_or,
    _check_no_dropped_or_alternative,
)


def check_recipe(
    recipe_path: Union[str, Path],
    *,
    strict: bool = False,
) -> ConformanceReport:
    """Run every conformance check against the recipe at *recipe_path*.

    Args:
        recipe_path: The recipe to check. Parsed here, so this works on a
            recipe that has never been run.
        strict: Raise :class:`RecipeConformanceError` when there are
            error-level findings. Warnings never raise.

    Returns:
        A :class:`ConformanceReport`.

    Raises:
        RecipeConformanceError: With *strict* and at least one error.
        FileNotFoundError: The recipe does not exist. Not folded into a
            finding: a missing recipe is the caller's mistake, not the
            recipe's, and reporting it as a conformance failure would
            invite treating it as tolerable.
    """
    recipe_path = str(recipe_path)
    lines = Path(recipe_path).read_text(encoding="utf-8").splitlines()
    recipe = RecipeParser().parse(recipe_path)

    findings: List[Finding] = []
    for check in CHECKS:
        findings.extend(check(recipe, lines))

    report = ConformanceReport(recipe_path=recipe_path,
                               findings=tuple(findings))
    if strict:
        report.raise_if_errors()
    return report
