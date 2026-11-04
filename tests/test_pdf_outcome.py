"""PDF pipeline 5-3: scan status and document outcome, as tables.

These rules decide whether a document is reported clean. The case that must
never happen: a document reported clean that was not fully read. So every
way of not reading it -- a scan off, the page limit, a page error, GLiNER
failing, pypdf failing alone, a document that will not open, a file too
large, a source refusal -- is checked to make it incomplete, and zero
findings on an incomplete document is checked to be not clean.
"""
from __future__ import annotations

import pytest

from deid_lab.pdf.annotations import XFA_FORM
from deid_lab.pdf.config import SCANS
from deid_lab.pdf.document import PdfErrorKind, PdfProblem
from deid_lab.pdf.outcome import (ERROR, NON_BLOCKING_KINDS, NOT_RUN, PARTIAL, RAN,
                                  Outcome, document_outcome, is_cut, scan_status)
from deid_lab.pdf.scan import GLINER_FAILED, ScanError

ALL_RAN = dict.fromkeys(SCANS, RAN)
NONE_RAN = dict.fromkeys(SCANS, NOT_RUN)


def err(kind, page=None):
    return ScanError(page, kind, "detail")


# ──────────────────────────────────────────────────────────────── is_cut ──
@pytest.mark.parametrize("pages, limit, cut", [
    (10, None, False), (10, 3, True), (3, 3, False), (2, 3, False), (4, 3, True),
    (None, 3, False), (1, 1, False)])
def test_is_cut(pages, limit, cut):
    assert is_cut(pages, limit) is cut


# ─────────────────────────────────────────────────────────── scan_status ──
#: (enabled, opened, page_errors, scan_errors, cut_by_limit) -> status
STATUS_TABLE = [
    ("off", (False, True, 0, (), False), NOT_RUN),
    ("off, even with errors", (False, True, 2, (err(GLINER_FAILED),), True), NOT_RUN),
    ("not opened", (True, False, 0, (), False), NOT_RUN),
    ("clean read", (True, True, 0, (), False), RAN),
    ("cut by the limit", (True, True, 0, (), True), PARTIAL),
    ("a page error", (True, True, 1, (), False), ERROR),
    ("a page error outranks the limit", (True, True, 1, (), True), ERROR),
    ("GLiNER failed", (True, True, 0, (err(GLINER_FAILED, 2),), False), ERROR),
    ("GLiNER failed outranks the limit", (True, True, 0, (err(GLINER_FAILED),), True), ERROR),
    ("pypdf could not read it", (True, True, 0,
                                 (err(PdfErrorKind.METADATA_UNREADABLE.value),), False), ERROR),
    ("the enum itself", (True, True, 0, (PdfErrorKind.METADATA_UNREADABLE,), False), ERROR),
    ("a page-level ScanError", (True, True, 0,
                                (err(PdfErrorKind.PAGE_LOAD_FAILED.value, 3),), False), ERROR),
    ("another scan's error kind", (True, True, 0, (err("form_fields_unread"),), False), ERROR),
    ("XFA alone stays ran", (True, True, 0, (err(XFA_FORM),), False), RAN),
    ("XFA with the limit is partial", (True, True, 0, (err(XFA_FORM),), True), PARTIAL),
    ("XFA does not hide GLiNER", (True, True, 0, (err(XFA_FORM), err(GLINER_FAILED)), False),
     ERROR),
    ("a plain kind string", (True, True, 0, (GLINER_FAILED,), False), ERROR),
]


@pytest.mark.parametrize("args, expected", [(a, e) for _n, a, e in STATUS_TABLE],
                         ids=[n for n, _a, _e in STATUS_TABLE])
def test_scan_status(args, expected):
    assert scan_status(*args) == expected


def test_only_xfa_is_non_blocking():
    assert NON_BLOCKING_KINDS == {"xfa_form"}


# ───────────────────────────────────────────────────── document_outcome ──
def outcome(**kwargs) -> Outcome:
    kwargs.setdefault("statuses", ALL_RAN)
    kwargs.setdefault("findings", 0)
    return document_outcome(**kwargs)


#: name, arguments, expected reasons
OUTCOME_TABLE = [
    ("every scan ran", {}, ()),
    ("XFA is not a reason", dict(scan_errors={"annotations": [err(XFA_FORM)]}), ()),
    ("a scan off", dict(statuses={**ALL_RAN, "metadata": NOT_RUN}, scans_off=["metadata"]),
     ("scan_off:metadata",)),
    ("two scans off, in scan order",
     dict(statuses={**ALL_RAN, "image": NOT_RUN, "annotations": NOT_RUN},
          scans_off=["annotations", "image"]),
     ("scan_off:image", "scan_off:annotations")),
    ("the page limit", dict(statuses={**ALL_RAN, "image": PARTIAL, "text_layer": PARTIAL}),
     ("page_limit",)),
    ("page errors counted", dict(statuses={**ALL_RAN, "image": ERROR},
                                 page_errors={"image": 2}), ("page_errors",)),
    ("a page-level ScanError", dict(statuses={**ALL_RAN, "text_layer": ERROR},
                                    scan_errors={"text_layer": [
                                        err(PdfErrorKind.RENDER_FAILED.value, 1)]}),
     ("page_errors",)),
    ("GLiNER failed", dict(statuses={**ALL_RAN, "metadata": ERROR},
                           scan_errors={"metadata": [err(GLINER_FAILED)]}), ("gliner_failed",)),
    ("pypdf failed, seen by the scans",
     dict(statuses={**ALL_RAN, "metadata": ERROR, "annotations": ERROR},
          scan_errors={"metadata": [err("metadata_unreadable")],
                       "annotations": [err("metadata_unreadable")]}),
     ("metadata_unreadable",)),
    ("pypdf failing alone", dict(problems=[PdfProblem(PdfErrorKind.METADATA_UNREADABLE, "x")]),
     ("metadata_unreadable",)),
    ("pypdf failing alone, metadata and annotations off",
     dict(statuses={**ALL_RAN, "metadata": NOT_RUN, "annotations": NOT_RUN},
          scans_off=["metadata", "annotations"],
          problems=[PdfErrorKind.METADATA_UNREADABLE]),
     ("scan_off:metadata", "scan_off:annotations", "metadata_unreadable")),
    ("another error kind is named", dict(statuses={**ALL_RAN, "annotations": ERROR},
                                         scan_errors={"annotations": [
                                             err("form_fields_unread")]}),
     ("form_fields_unread",)),
    ("encrypted", dict(statuses=NONE_RAN, open_error=PdfErrorKind.ENCRYPTED), ("encrypted",)),
    ("corrupt", dict(statuses=NONE_RAN, open_error="corrupt"), ("corrupt",)),
    ("page count mismatch", dict(statuses=NONE_RAN, open_error="page_count_mismatch"),
     ("page_count_mismatch",)),
    ("too large", dict(statuses=NONE_RAN, too_large=True), ("too_large",)),
    ("a source refusal", dict(statuses=NONE_RAN, source_status="not_pdf"), ("not_pdf",)),
    ("a member too large", dict(statuses=NONE_RAN, source_status="member_too_large"),
     ("member_too_large",)),
    ("not opened and a scan off", dict(statuses=NONE_RAN, open_error="encrypted",
                                       scans_off=["image"]),
     ("encrypted", "scan_off:image")),
    ("every reason, in order",
     dict(statuses={"image": PARTIAL, "text_layer": ERROR, "metadata": ERROR,
                    "annotations": NOT_RUN},
          scans_off=["annotations"], page_errors={"text_layer": 1},
          scan_errors={"metadata": [err("xmp_unparseable"), err(GLINER_FAILED),
                                    err("metadata_unreadable"), err("info_unreadable")]}),
     ("scan_off:annotations", "page_limit", "page_errors", "gliner_failed",
      "metadata_unreadable", "info_unreadable", "xmp_unparseable")),
    # no status goes unexplained
    ("an error with nothing behind it", dict(statuses={**ALL_RAN, "image": ERROR}),
     ("scan_error:image",)),
    ("not run on an opened document", dict(statuses={**ALL_RAN, "text_layer": NOT_RUN}),
     ("not_run:text_layer",)),
    ("a missing scan", dict(statuses={"image": RAN, "text_layer": RAN, "metadata": RAN}),
     ("not_run:annotations",)),
    ("an unknown status", dict(statuses={**ALL_RAN, "metadata": "done"}),
     ("unknown_status:metadata",)),
    # 5-14: a walked archive's own row is a container, not an unread document
    ("a walked archive's own row", dict(statuses=NONE_RAN, kind="archive"), ("container",)),
    ("a walked archive, scans off", dict(statuses=NONE_RAN, kind="archive",
                                         scans_off=["image"]), ("container",)),
    ("a corrupt archive is still a refusal",
     dict(statuses=NONE_RAN, kind="archive", source_status="corrupt_archive"),
     ("corrupt_archive",)),
    # 5-15: an attached file that is not a PDF is listed, its contents not scanned
    ("an attached file that is not a PDF", dict(statuses=NONE_RAN, kind="entry",
                                                source_status="not_pdf"),
     ("attached_not_pdf",)),
    ("an attached non-PDF, a scan off", dict(statuses=NONE_RAN, kind="entry",
                                             source_status="not_pdf", scans_off=["image"]),
     ("attached_not_pdf",)),
    ("a file named .pdf that is not one stays a refusal",
     dict(statuses=NONE_RAN, kind="pdf", source_status="not_pdf"), ("not_pdf",)),
    ("an entry refused for another reason",
     dict(statuses=NONE_RAN, kind="entry", source_status="member_too_large"),
     ("member_too_large",)),
    # 5-12: an exception no scan turned into a recorded error
    ("an unexpected error while scanning", dict(statuses=dict.fromkeys(SCANS, ERROR),
                                                unexpected="RuntimeError"),
     ("unexpected:RuntimeError",)),
    ("an unexpected error before opening", dict(statuses=NONE_RAN, unexpected="OSError"),
     ("unexpected:OSError",)),
    ("an unexpected error and a scan off",
     dict(statuses={**dict.fromkeys(SCANS, ERROR), "image": NOT_RUN}, scans_off=["image"],
          unexpected="KeyError"),
     ("unexpected:KeyError", "scan_off:image")),
]


@pytest.mark.parametrize("name", ["", "Runtime Error", "C:\\x.pdf", "a:b", "SSN 123", 3])
def test_unexpected_is_a_type_name_and_nothing_else(name):
    """The reason carries the exception's type name only -- never its
    message, which can carry a path or text read from a document."""
    with pytest.raises(ValueError, match="type name"):
        outcome(statuses=dict.fromkeys(SCANS, ERROR), unexpected=name)


@pytest.mark.parametrize("kwargs, reasons", [(k, r) for _n, k, r in OUTCOME_TABLE],
                         ids=[n for n, _k, _r in OUTCOME_TABLE])
def test_document_outcome(kwargs, reasons):
    for findings in (0, 3):
        result = outcome(findings=findings, **kwargs)
        assert result.incomplete_reasons == reasons
        assert result.complete is (not reasons)
        assert result.clean is (not reasons and findings == 0)


class TestClean:
    def test_clean_is_complete_with_no_findings(self):
        assert outcome() == Outcome(complete=True, incomplete_reasons=(), clean=True)

    def test_a_finding_is_not_clean(self):
        assert outcome(findings=1) == Outcome(complete=True, incomplete_reasons=(),
                                              clean=False)

    @pytest.mark.parametrize("kwargs", [
        dict(statuses=NONE_RAN, open_error="encrypted"),
        dict(statuses=NONE_RAN, open_error="corrupt"),
        dict(statuses=NONE_RAN, open_error="page_count_mismatch"),
        dict(statuses=NONE_RAN, too_large=True),
        dict(statuses={**ALL_RAN, "image": PARTIAL}),
        dict(statuses={**ALL_RAN, "image": NOT_RUN}, scans_off=["image"]),
        dict(problems=["metadata_unreadable"]),
        dict(statuses=dict.fromkeys(SCANS, ERROR), unexpected="RuntimeError"),
        dict(statuses=NONE_RAN, kind="archive"),
        dict(statuses=NONE_RAN, kind="entry", source_status="not_pdf"),
    ], ids=["encrypted", "corrupt", "mismatch", "too_large", "page_limit", "scan_off",
            "pypdf_alone", "unexpected", "container", "attached_not_pdf"])
    def test_zero_findings_on_an_incomplete_document_is_not_clean(self, kwargs):
        result = outcome(findings=0, **kwargs)
        assert not result.complete
        assert not result.clean

    def test_a_limit_equal_to_the_page_count_is_read_whole(self):
        statuses = {name: scan_status(True, True, 0, (), is_cut(5, 5)) for name in SCANS}
        assert outcome(statuses=statuses).clean


class TestTheRulesTogether:
    """scan_status feeding document_outcome, as the runner will."""

    def run(self, *, opened=True, off=(), pages=4, limit=None, errors=None, page_errors=None,
            findings=0, **rest):
        errors, page_errors = errors or {}, page_errors or {}
        statuses = {name: scan_status(name not in off, opened, page_errors.get(name, 0),
                                      errors.get(name, ()),
                                      is_cut(pages, limit) and name in ("image", "text_layer"))
                    for name in SCANS}
        return document_outcome(statuses=statuses, findings=findings, scan_errors=errors,
                                page_errors=page_errors, scans_off=off, **rest)

    def test_a_full_read(self):
        assert self.run().clean

    def test_the_limit_never_touches_metadata_or_annotations(self):
        result = self.run(limit=2, off=("image", "text_layer"))
        assert result.incomplete_reasons == ("scan_off:image", "scan_off:text_layer")

    def test_the_limit(self):
        assert self.run(limit=2).incomplete_reasons == ("page_limit",)
        assert self.run(limit=4).clean

    def test_xfa(self):
        assert self.run(errors={"annotations": [err(XFA_FORM)]}).clean

    def test_unopened(self):
        result = self.run(opened=False, open_error="encrypted")
        assert result.incomplete_reasons == ("encrypted",) and not result.clean
