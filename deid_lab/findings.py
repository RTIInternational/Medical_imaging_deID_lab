"""One shape for everything this library reports rather than raises.

Two preflight checks produce findings -- :mod:`deid_lab.recipe.conformance`
over a recipe, and :meth:`deid_lab.runner.RunConfig.validate` over a whole
configuration -- and ``validate()`` folds the recipe's findings into its own.
That merge is the reason the shape is shared: two nearly-identical ``Finding``
classes would have to be converted between, and the conversion is where the
level or the message gets lost.

**Levels.** The distinction is about what a reader should do, not about how
sure the check is:

``error``
    The run will protect less than the configuration asks. Something is
    wrong that no amount of context makes acceptable.

``warn``
    A setting does less than it appears to, or a hazard is latent -- real,
    but not yet reachable. A recipe's discarded ``||`` alternatives are the
    example: nothing evaluates filter rules until Phase 6.

``info``
    A legitimate setting with a consequence worth stating once. Never a
    defect. The built-in PII patterns being on is the example -- correct for
    most modalities, wrong for measurement-dense ultrasound.

Reporting is always the default and raising is opt-in, because a caller may be
checking a configuration it cannot change.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Optional, Tuple

logger = logging.getLogger(__name__)

ERROR = "error"
WARN = "warn"
INFO = "info"

#: Severest first, so a report can be ordered for reading.
LEVEL_ORDER = {ERROR: 0, WARN: 1, INFO: 2}


@dataclass(frozen=True)
class Finding:
    """One thing worth telling the operator before the run starts.

    *check* is a stable kebab-case slug, so a caller can suppress or count a
    specific finding without matching on prose.

    *remedy* is a separate field rather than a sentence tacked onto *message*
    because a finding the reader cannot act on is noise, and noise is what
    teaches an operator to skim the report -- which is how the finding that
    mattered gets missed. Separating it makes "every finding is actionable"
    a property a test can assert, instead of something to be checked by
    reading. It is required for ``error`` and ``warn``; a ``note`` may have
    none, since there is nothing to fix.
    """

    check: str
    level: str
    message: str
    remedy: str = ""
    line: Optional[int] = None

    def __post_init__(self):
        if self.level in (ERROR, WARN) and not self.remedy:
            raise ValueError(
                f"{self.check}: an {self.level}-level finding needs a remedy"
            )

    def __str__(self) -> str:
        where = f" (line {self.line})" if self.line else ""
        tail = f" -> {self.remedy}" if self.remedy else ""
        return f"[{self.level}] {self.check}{where}: {self.message}{tail}"


@dataclass(frozen=True)
class Report:
    """The findings from one check, over one thing.

    Deliberately **always truthy**: ``if report:`` reads as "there is a
    problem" to half its readers and "there is a report" to the other half,
    and it is always the second. Ask :attr:`ok`, :attr:`errors` or
    :attr:`warnings`.
    """

    source: str
    findings: Tuple[Finding, ...] = field(default_factory=tuple)

    @property
    def errors(self) -> Tuple[Finding, ...]:
        return tuple(f for f in self.findings if f.level == ERROR)

    @property
    def warnings(self) -> Tuple[Finding, ...]:
        return tuple(f for f in self.findings if f.level == WARN)

    @property
    def notes(self) -> Tuple[Finding, ...]:
        """Info-level findings. Called *notes* so ``.info`` cannot be read as a
        boolean the way ``.errors`` can be read as a count."""
        return tuple(f for f in self.findings if f.level == INFO)

    @property
    def ok(self) -> bool:
        """True when there is nothing at all to say -- notes included."""
        return not self.findings

    @property
    def clean(self) -> bool:
        """True when there are no errors. Warnings and notes are allowed.

        The distinction from :attr:`ok` matters: the production recipe has
        fourteen warnings and must still be usable, so ``clean`` is what a
        gate should test and ``ok`` is what a "nothing to report" message
        should test.
        """
        return not self.errors

    def ordered(self) -> Tuple[Finding, ...]:
        """Findings severest first, stable within a level."""
        return tuple(sorted(self.findings,
                            key=lambda f: LEVEL_ORDER.get(f.level, 99)))

    def summary(self) -> str:
        if self.ok:
            return f"{self.source}: checks passed"
        counts = (f"{len(self.errors)} error(s), {len(self.warnings)} "
                  f"warning(s), {len(self.notes)} note(s)")
        return "\n".join([f"{self.source}: {counts}"]
                         + [f"  {f}" for f in self.ordered()])

    def log(self) -> None:
        """Send findings to the logger at a level matching their meaning.

        Errors and warnings both go out at WARNING, because the logging
        contract in ``logging_config`` reserves WARNING for "the run protected
        less than you asked" -- which is what both mean. Notes go at INFO,
        since a note is never a defect.
        """
        for finding in self.ordered():
            if finding.level == INFO:
                logger.info("%s", finding)
            else:
                logger.warning("%s", finding)

    def merge(self, other: "Report") -> "Report":
        """This report's findings followed by *other*'s, under this source."""
        return Report(source=self.source,
                      findings=self.findings + other.findings)
