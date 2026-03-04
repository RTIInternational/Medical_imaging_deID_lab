"""Core data types and models."""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any
from datetime import datetime


class FilterType(str, Enum):
    """Recipe filter type."""
    WHITELIST = "whitelist"
    GRAYLIST = "graylist"
    BLACKLIST = "blacklist"


class ActionType(str, Enum):
    """Header action type."""
    BLANK = "blank"
    REPLACE = "replace"
    REMOVE = "remove"


class FillColor(str, Enum):
    """Pixel redaction fill color."""
    BLACK = "black"
    WHITE = "white"


@dataclass
class Coordinate:
    """Rectangle coordinates (x, y, width, height)."""
    x: int
    y: int
    width: int
    height: int


@dataclass
class PredicateComparison:
    """A single predicate comparison (e.g., 'contains Manufacturer GE')."""
    operator: str  # 'contains', 'missing', 'empty', 'equals'
    tag_name: str
    value: Optional[str] = None  # Value to match (if applicable)


@dataclass
class Rule:
    """A LABEL rule from the recipe."""
    label: str
    filter_type: FilterType
    predicates: List[List[PredicateComparison]]  # List of AND groups; outer list is OR
    pixel_redaction: List[Coordinate] = field(default_factory=list)
    fill_color: FillColor = FillColor.BLACK


@dataclass
class HeaderAction:
    """A header de-identification action."""
    tag_name: str
    action_type: ActionType
    value: Optional[str] = None  # For REPLACE actions, e.g., 'func:set_year'


@dataclass
class RegexRemoval:
    """A regex-based tag removal."""
    pattern: str  # E.g., '^50.{6}$'


@dataclass
class Recipe:
    """Parsed de-identification recipe."""
    rules: List[Rule] = field(default_factory=list)
    header_actions: List[HeaderAction] = field(default_factory=list)
    regex_removals: List[RegexRemoval] = field(default_factory=list)


@dataclass
class JobMetadata:
    """Metadata for a de-identification job."""
    job_id: str
    created_at: datetime
    recipe_path: str
    input_dir: str
    output_dir: str
    status: str  # 'running', 'completed', 'failed'
    total_files: int = 0
    processed_files: int = 0
    failed_files: int = 0
    errors: List[str] = field(default_factory=list)


@dataclass
class FileAuditLog:
    """Audit log for a single file."""
    file_path: str
    file_type: str  # 'dicom', 'nifti'
    input_hash: str
    output_hash: str = ""
    applied_rules: List[str] = field(default_factory=list)
    tags_blanked: List[str] = field(default_factory=list)
    tags_replaced: Dict[str, Any] = field(default_factory=dict)
    tags_removed: List[str] = field(default_factory=list)
    pixel_regions_redacted: List[Dict[str, int]] = field(default_factory=list)
    detected_pii: List[Dict[str, Any]] = field(default_factory=list)
    processing_time_sec: float = 0.0
    errors: List[str] = field(default_factory=list)
    success: bool = True
