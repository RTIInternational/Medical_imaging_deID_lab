"""Rule evaluation engine for DICOM datasets."""
from __future__ import annotations
from typing import List, Optional, Tuple

from pydicom.dataset import Dataset
from deid_lab.types import Rule, FilterType, PredicateComparison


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
            # Try to get the value directly by attribute name
            value = getattr(dataset, tag_name, None)
            if value is not None:
                return value

            # Try common tag aliases
            aliases = {
                "ManufacturerModelName": "ManufacturerModelName",
                "Modality": "Modality",
                "ImageType": "ImageType",
                "BurnedInAnnotation": "BurnedInAnnotation",
                "SeriesDescription": "SeriesDescription",
                "Manufacturer": "Manufacturer",
                "OverlayDescription": "OverlayDescription",
                "ImplementationVersionName": "ImplementationVersionName",
                "Rows": "Rows",
                "Columns": "Columns",
                "WindowWidth": "WindowWidth",
                "CodeMeaning": "CodeMeaning",
                "CommentsOnRadiationDose": "CommentsOnRadiationDose",
                "DateOfSecondaryCapture": "DateOfSecondaryCapture",
                "SecondaryCaptureDeviceManufacturer": "SecondaryCaptureDeviceManufacturer",
                "SecondaryCaptureDeviceManufacturerModelName": "SecondaryCaptureDeviceManufacturerModelName",
                "SecondaryCaptureDeviceSoftwareVersions": "SecondaryCaptureDeviceSoftwareVersions",
            }

            if tag_name in aliases:
                value = getattr(dataset, aliases[tag_name], None)
                if value is not None:
                    return value

            return None

        except Exception:
            return None

    def get_matching_rules(
        self, dataset: Dataset, rules: List[Rule]
    ) -> Tuple[List[Rule], List[Rule], List[Rule]]:
        """
        Classify dataset against all rules.

        Returns: (whitelist_hits, graylist_hits, blacklist_hits)
        """
        whitelist = []
        graylist = []
        blacklist = []

        for rule in rules:
            if self.evaluate_dataset(dataset, rule):
                if rule.filter_type == FilterType.WHITELIST:
                    whitelist.append(rule)
                elif rule.filter_type == FilterType.GRAYLIST:
                    graylist.append(rule)
                elif rule.filter_type == FilterType.BLACKLIST:
                    blacklist.append(rule)

        return whitelist, graylist, blacklist
