"""Recipe parser for pydicom-style de-identification recipes."""
from __future__ import annotations

import logging
import os
import re
from typing import List, Optional, Tuple

from deid_lab.types import (
    Recipe,
    Rule,
    FilterType,
    HeaderAction,
    ActionType,
    RegexRemoval,
    PredicateComparison,
    Coordinate,
    FillColor,
)

logger = logging.getLogger(__name__)


class RecipeParser:
    """Parser for pydicom de-identification recipe format.

    Stateless across sections: everything a section needs is passed to the
    method that parses it.  The parser used to hold ``current_filter_type``
    between calls, which is what let one section's list type leak into
    another's rules.
    """

    def parse(self, recipe_path: str) -> Recipe:
        """Parse a recipe file and return a Recipe object."""
        with open(recipe_path, "r", encoding="utf-8") as f:
            content = f.read()

        recipe = Recipe()

        # Split into sections
        sections = self._split_sections(content)

        for section_type, filter_type, lines in sections:
            if section_type == "filter":
                self._parse_filter_section(lines, recipe, filter_type)
            elif section_type == "header":
                self._parse_header_section(lines, recipe)

        if recipe.rules:
            logger.warning(
                "%s: %d %%filter rule(s) parsed but NOT applied. Nothing in the "
                "pipeline evaluates recipe.rules, so whitelist/graylist/blacklist "
                "sections currently have no effect on which files are processed. "
                "Header actions and pixel redaction are unaffected.",
                os.path.basename(recipe_path),
                len(recipe.rules),
            )

        return recipe

    def _split_sections(
        self, content: str
    ) -> List[Tuple[str, Optional[FilterType], List[str]]]:
        """Split content into filter and header sections.

        Each section carries its own filter type.  It used to be stored on the
        parser instead, as ``self.current_filter_type``, and assigned here
        while scanning the whole file -- but the sections are not *parsed*
        until this method has returned, so by then the attribute held whatever
        the last ``%filter`` line said and every rule in the file inherited
        it.  Both shipped recipes declare whitelist, graylist and blacklist;
        every rule in them came out blacklist.
        """
        sections: List[Tuple[str, Optional[FilterType], List[str]]] = []
        current_section: Optional[str] = None
        current_filter: Optional[FilterType] = None
        current_lines: List[str] = []

        def flush():
            if current_section and current_lines:
                sections.append((current_section, current_filter, list(current_lines)))

        for line in content.split("\n"):
            stripped = line.strip()

            # Check for section markers
            if stripped.startswith("%filter"):
                flush()
                current_section = "filter"
                current_filter = self._parse_filter_type(stripped)
                current_lines = []
            elif stripped.startswith("%header"):
                flush()
                current_section = "header"
                current_filter = None
                current_lines = []
            elif stripped and not stripped.startswith("#"):
                # Skip comments and empty lines
                current_lines.append(line)

        flush()
        return sections

    @staticmethod
    def _parse_filter_type(marker_line: str) -> Optional[FilterType]:
        """Read the list name off a ``%filter <name>`` line.

        Returns ``None`` when the name is missing or unrecognised, which makes
        the section's rules skip rather than silently adopt a neighbouring
        section's type.  Warned about rather than raised: the header actions
        in the same file are what actually de-identify today, and one typo in
        a filter name should not stop them being applied.
        """
        parts = marker_line.split()
        if len(parts) < 2 or parts[1].startswith("#"):
            logger.warning(
                "Recipe: '%s' names no list. A filter section must be "
                "'%%filter whitelist', 'graylist' or 'blacklist'; the rules in "
                "this section will be ignored.",
                marker_line.strip(),
            )
            return None

        name = parts[1].lower()
        try:
            return FilterType(name)
        except ValueError:
            logger.warning(
                "Recipe: unknown filter list '%s' in '%s'. Expected one of "
                "%s; the rules in this section will be ignored.",
                parts[1],
                marker_line.strip(),
                ", ".join(f.value for f in FilterType),
            )
            return None

    def _parse_filter_section(
        self,
        lines: List[str],
        recipe: Recipe,
        filter_type: Optional[FilterType],
    ):
        """Parse a filter section (whitelist/graylist/blacklist).

        *filter_type* comes from this section's own ``%filter`` marker.  When
        it is ``None`` the marker was missing or unrecognised, and the
        section's rules are skipped -- adopting a neighbouring section's type
        instead is what bug #14 did.
        """
        if filter_type is None:
            return

        current_label = None
        predicates = []
        pixel_coordinates = []
        fill_color = FillColor.BLACK

        for line in lines:
            stripped = line.strip()

            if not stripped or stripped.startswith("#"):
                continue

            if stripped.startswith("LABEL"):
                # Save previous rule if any
                if current_label:
                    rule = Rule(
                        label=current_label,
                        filter_type=filter_type,
                        predicates=predicates,
                        pixel_redaction=pixel_coordinates,
                        fill_color=fill_color,
                    )
                    recipe.rules.append(rule)

                # Extract label (everything after LABEL until # or end)
                match = re.match(r"LABEL\s+(.+?)(?:\s*#.*)?$", stripped)
                if match:
                    current_label = match.group(1).strip()
                predicates = []
                pixel_coordinates = []
                fill_color = FillColor.BLACK

            elif stripped.startswith("contains"):
                comp = self._parse_predicate(stripped)
                if comp:
                    predicates.append([comp])

            elif stripped.startswith("missing"):
                comp = self._parse_predicate(stripped)
                if comp:
                    predicates.append([comp])

            elif stripped.startswith("empty"):
                comp = self._parse_predicate(stripped)
                if comp:
                    predicates.append([comp])

            elif stripped.startswith("equals"):
                comp = self._parse_predicate(stripped)
                if comp:
                    predicates.append([comp])

            elif stripped.startswith("+"):
                # Continuation of previous predicate (AND logic)
                rest = stripped[1:].strip()
                comp = self._parse_predicate(rest)
                if comp and predicates:
                    predicates[-1].append(comp)

            elif stripped.startswith("||"):
                # OR logic - not currently used in simple parsing, but noted
                pass

            elif "coordinates" in stripped.lower():
                coords = self._parse_coordinates(stripped)
                if coords:
                    pixel_coordinates.append(coords)

        # Save final rule
        if current_label:
            rule = Rule(
                label=current_label,
                filter_type=filter_type,
                predicates=predicates,
                pixel_redaction=pixel_coordinates,
                fill_color=fill_color,
            )
            recipe.rules.append(rule)

    def _parse_header_section(self, lines: List[str], recipe: Recipe):
        """Parse a header section with de-identification actions."""
        for line in lines:
            stripped = line.strip()

            if not stripped or stripped.startswith("#"):
                continue

            # BLANK tag_name
            if stripped.startswith("BLANK"):
                parts = stripped.split()
                if len(parts) > 1:
                    tag_name = parts[1]
                    action = HeaderAction(
                        tag_name=tag_name, action_type=ActionType.BLANK
                    )
                    recipe.header_actions.append(action)

            # REPLACE tag_name function
            elif stripped.startswith("REPLACE"):
                parts = stripped.split()
                if len(parts) >= 3:
                    tag_name = parts[1]
                    value = parts[2]
                    action = HeaderAction(
                        tag_name=tag_name, action_type=ActionType.REPLACE, value=value
                    )
                    recipe.header_actions.append(action)

            # REMOVE pattern_type:pattern
            elif stripped.startswith("REMOVE"):
                match = re.search(r"REMOVE\s+contains:(.+)", stripped)
                if match:
                    pattern = match.group(1).strip()
                    removal = RegexRemoval(pattern=pattern)
                    recipe.regex_removals.append(removal)

    def _parse_predicate(self, line: str) -> Optional[PredicateComparison]:
        """Parse a single predicate line."""
        stripped = line.strip()

        # missing tag || empty tag
        if stripped.startswith("missing"):
            match = re.match(r"missing\s+(\w+)\s*(?:\|\|\s*empty\s+\w+)?", stripped)
            if match:
                return PredicateComparison(operator="missing", tag_name=match.group(1))

        # empty tag
        if stripped.startswith("empty"):
            match = re.match(r"empty\s+(\w+)", stripped)
            if match:
                return PredicateComparison(operator="empty", tag_name=match.group(1))

        # equals tag value
        if stripped.startswith("equals"):
            match = re.match(r"equals\s+(\w+)\s+(\S+)", stripped)
            if match:
                return PredicateComparison(
                    operator="equals", tag_name=match.group(1), value=match.group(2)
                )

        # contains tag value
        if stripped.startswith("contains"):
            match = re.match(r"contains\s+(\w+)\s+(.+)", stripped)
            if match:
                value = match.group(2).strip()
                return PredicateComparison(
                    operator="contains", tag_name=match.group(1), value=value
                )

        return None

    def _parse_coordinates(self, line: str) -> Optional[Coordinate]:
        """Parse coordinate line (x, y, width, height).

        ⚠️ **x and y may be negative.** CTP defines the quadruple as left, top,
        width, height, and states that a negative ``x`` spaces the region in
        from the *right* edge and a negative ``y`` up from the *bottom*. That
        is how a rule is written to survive one scanner producing the same
        layout at two frame sizes.

        Matching ``(\\d+)`` here was defect #17: the line simply did not match,
        ``_parse_coordinates`` returned ``None``, the ``if coords:`` guard at
        the call site skipped it, and **the rule kept matching with one region
        fewer** -- silently, with the run reporting success. Sizes stay
        unsigned; a negative width or height is not a CTP spelling of
        anything, and :meth:`Coordinate.resolve` rejects it.
        """
        # Match both 'coordinates' and 'ctpcoordinates'
        match = re.search(
            r"(?:ctp)?coordinates\s+(-?\d+)\s*,\s*(-?\d+)\s*,\s*(\d+)\s*,\s*(\d+)",
            line,
        )
        if match:
            x, y, w, h = map(int, match.groups())
            return Coordinate(x=x, y=y, width=w, height=h)
        return None
