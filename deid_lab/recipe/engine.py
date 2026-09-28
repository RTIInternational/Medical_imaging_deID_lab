"""Rule evaluation engine for DICOM datasets."""
from __future__ import annotations
from typing import List, Optional

from pydicom.dataset import Dataset
from deid_lab.types import Rule, PredicateComparison


class RuleEngine:
    """Evaluates de-identification rules against DICOM datasets."""

    def evaluate_dataset(self, dataset: Dataset, rule: Rule) -> bool:
        """
        Evaluate whether a dataset matches a rule.

        Returns True if the dataset satisfies the rule's predicates.
        """
        # Process predicates: each sublist is an AND group, outer list is implicitly ORed
        for and_group in rule.predicates:
            if self._evaluate_and_group(dataset, and_group):
                return True

        # If no predicates, rule doesn't apply
        return len(rule.predicates) == 0

    def _evaluate_and_group(
        self, dataset: Dataset, predicates: List[PredicateComparison]
    ) -> bool:
        """Evaluate an AND group of predicates (all must be true)."""
        for predicate in predicates:
            if not self._evaluate_predicate(dataset, predicate):
                return False
        return True

    def _evaluate_predicate(
        self, dataset: Dataset, predicate: PredicateComparison
    ) -> bool:
        """Evaluate a single predicate."""
        value = self._get_tag_value(dataset, predicate.tag_name)

        if predicate.operator == "missing":
            return value is None

        elif predicate.operator == "empty":
            return value is None or value == "" or (isinstance(value, str) and not value.strip())

        elif predicate.operator == "equals":
            if value is None:
                return False
            # Handle pipe-separated alternatives
            alternatives = predicate.value.split("|") if predicate.value else []
            return str(value) in alternatives

        elif predicate.operator == "contains":
            if value is None:
                return False
            value_str = str(value)
            # Handle pipe-separated alternatives
            alternatives = predicate.value.split("|") if predicate.value else []
            return any(alt.strip() in value_str for alt in alternatives)

        return False

    def _get_tag_value(self, dataset: Dataset, tag_name: str) -> Optional[str]:
        """
        Get a tag value from the dataset by name.

        Returns the value or None if not found.
        """
        try:
            return getattr(dataset, tag_name, None)
        except Exception:
            # pydicom's Dataset.__getattr__ can raise on malformed elements.
            return None

    # 9c: ``get_matching_rules`` removed -- it classified a dataset against
    # every rule and returned three lists, and nothing called it. The engine's
    # live entry point is ``evaluate_dataset`` above, applied per rule by the
    # processor, which is what bug #14's filter-type fix operates on.
