"""Batch triage: look at an unseen set of files before deciding how to redact it.

Phase 6a. This package answers "what am I looking at, and would OCR catch it"
for a batch nobody has inspected yet. It is the instrument for a decision the
operator makes per layout: OCR and NLP, a pre-defined bounding box, or both.

The pieces are deliberately separate, because they fail differently:

- :mod:`~deid_lab.triage.source` opens an input -- a local directory or an
  ``s3://`` prefix -- and hands back the names, a cheap header reader and a
  full loader (7i-a).
- :mod:`~deid_lab.triage.survey` reads every header once, cheaply, and feeds
  both reducers below (7g).
- :mod:`~deid_lab.triage.grouping` turns a pile of paths into a handful of
  layouts, from those reads.
- :mod:`~deid_lab.triage.review` samples the layouts, runs OCR and the
  classifier, and reports what it found without writing anything (7h).
- :mod:`~deid_lab.triage.render` draws what OCR read onto a viewable image,
  labelled with what the classifier made of it.
- :mod:`~deid_lab.triage.candidates` turns boxes on a picture into a
  bounding-box rule that :func:`deid_lab.redaction.tag_based_boxes.load_rules_from_json`
  can load.
- :mod:`~deid_lab.triage.validate` checks whether such a rule covers the text
  it was drawn for -- a box that misses by twenty pixels looks exactly like
  one that works.

⚠️ **Nothing here can tell you PHI is gone.** Text the OCR never read is
indistinguishable, to this code, from text that is not there -- which is
exactly how a redaction run reports success while leaving a date of birth on
the image. Every report keeps "read it" separate from "never read it", and the
second category is the one for the eye. A tool that merges them is worse than
no tool, because it looks like assurance.

⚠️ **Read-only.** Nothing in this package writes a DICOM file, which is what
keeps it outside the redaction contract: it can change without a
byte-identical differential.
"""
from deid_lab.triage.candidates import (
    BoxCandidate,
    cluster_boxes,
    rule_for_group,
    rules_from_recipe,
    write_rules_json,
)
from deid_lab.triage.grouping import (
    DEFAULT_KEY_TAGS,
    DEFAULT_REPORT_TAGS,
    LayoutGroup,
    LayoutKey,
    group_by_layout,
    read_layout_fields,
)
from deid_lab.triage.render import (
    BoxAnnotation,
    annotate_frame,
    draw_rule_boxes,
    frame_for_display,
    save_png,
)
from deid_lab.triage.review import (
    FrameReview,
    GroupReview,
    TriageReview,
    format_review,
    review_batch,
    write_review,
)
from deid_lab.triage.source import (
    BatchSource,
    open_batch,
)
from deid_lab.triage.survey import (
    SURVEY_WORKERS,
    SurveyRow,
    dataset_from_bytes,
    format_values,
    group_rows,
    load_survey,
    local_header_reader,
    s3_header_reader,
    save_survey,
    survey_headers,
    survey_progress,
    tags_from_recipe,
    values_by_tag,
)
from deid_lab.triage.validate import (
    BoxCoverage,
    CoverageReport,
    RuleCoverage,
    check_rule_coverage,
    format_report,
)

__all__ = [
    "annotate_frame",
    "BatchSource",
    "BoxAnnotation",
    "BoxCandidate",
    "BoxCoverage",
    "check_rule_coverage",
    "cluster_boxes",
    "CoverageReport",
    "dataset_from_bytes",
    "DEFAULT_KEY_TAGS",
    "DEFAULT_REPORT_TAGS",
    "draw_rule_boxes",
    "format_report",
    "format_review",
    "format_values",
    "frame_for_display",
    "FrameReview",
    "group_by_layout",
    "group_rows",
    "GroupReview",
    "LayoutGroup",
    "LayoutKey",
    "load_survey",
    "local_header_reader",
    "open_batch",
    "read_layout_fields",
    "review_batch",
    "rule_for_group",
    "RuleCoverage",
    "rules_from_recipe",
    "s3_header_reader",
    "save_png",
    "save_survey",
    "survey_headers",
    "survey_progress",
    "SURVEY_WORKERS",
    "SurveyRow",
    "tags_from_recipe",
    "TriageReview",
    "values_by_tag",
    "write_review",
    "write_rules_json",
]
