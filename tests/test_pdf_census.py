"""PDF pipeline 5-2: the census, and preflight checks 15-19.

The census opens every selected document the way the run will (source, then
pdfium + pypdf -- no model) and counts pages, failures and sizes. Checked on
the synthetic sets S1-S11 and the 2a container shapes: archive members are
documents, each with its own page limit; S9's failures are counted as
failures; the estimate uses each document's pages up to the limit; and
nothing printed or logged names a file.
"""
from __future__ import annotations

import io
import logging
import re
import shutil
from pathlib import Path

import pytest

pytest.importorskip("pypdfium2")
pytest.importorskip("pypdf")
pytest.importorskip("reportlab")

import pdf_corpus  # noqa: E402
from pdf_containers_fixtures import std_zip, tiny_pdf  # noqa: E402

from deid_lab.findings import ERROR, INFO, WARN  # noqa: E402
from deid_lab.pdf import memory  # noqa: E402
from deid_lab.pdf.census import Census, DocumentCensus, take_census  # noqa: E402
from deid_lab.pdf.config import ESTIMATE_SECONDS_PER_PAGE, PdfReviewConfig  # noqa: E402
from deid_lab.pdf.containers import ArchiveLimits  # noqa: E402
from deid_lab.pdf.discover import discover_pdfs  # noqa: E402
from deid_lab.pdf.records import identity_of  # noqa: E402
from deid_lab.pdf.workdir import WORK_DIRNAME  # noqa: E402


@pytest.fixture(autouse=True)
def plenty_of_memory(monkeypatch):
    monkeypatch.setattr(memory, "available_memory", lambda: 10 ** 12)


@pytest.fixture(scope="module")
def synth(tmp_path_factory):
    return pdf_corpus.synth_corpus(tmp_path_factory)


@pytest.fixture(scope="module")
def synth_census(synth, tmp_path_factory):
    folder, _manifest = synth
    review = tmp_path_factory.mktemp("census_review")
    return take_census(discover_pdfs(str(folder)), review_dir=review)


def pages_pdf(n: int, text: str = "Synthetic page") -> bytes:
    from reportlab.pdfgen import canvas

    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=(200, 200), invariant=1)
    for i in range(n):
        c.drawString(20, 100, f"{text} {i + 1}")
        c.showPage()
    c.save()
    return buf.getvalue()


def opened_docs(manifest):
    return [d for d in manifest["documents"] if d["is_pdf"] and d["expected_error"] is None]


def checks(report, level=None):
    return [f.check for f in report.findings if level is None or f.level == level]


# ───────────────────────────────────────────────────────── the synthetic sets ──
class TestOnTheSyntheticSets:
    def test_every_document_is_counted_archive_members_too(self, synth, synth_census):
        _folder, manifest = synth
        census = synth_census
        assert census.counted
        opened = [d for d in census.documents if d.opened]
        assert len(opened) == len(opened_docs(manifest))
        # S8: one PDF in each of the three archives, each its own document
        members = [d for d in opened if d.in_archive]
        assert len(members) == 3
        assert sorted(len(d.chain) for d in members) == [2, 2, 3]
        assert all(d.page_count == 1 for d in members)

    def test_pages_are_the_manifests(self, synth, synth_census):
        _folder, manifest = synth
        assert synth_census.pages() == sum(len(d["pages"]) for d in opened_docs(manifest))

    def test_s9_failures_are_counted_as_failures(self, synth_census):
        assert synth_census.unopened() == {"encrypted": 1, "corrupt": 1}
        assert synth_census.refusals() == {"not_pdf": 1}
        failed = [d for d in synth_census.documents if d.error_kind]
        assert len(failed) == 2
        assert not any(d.opened or d.page_count for d in failed)
        owner_only = [d for d in synth_census.documents
                      if d.chain[-1].endswith("s9_owner_only.pdf")]
        assert owner_only[0].opened and owner_only[0].page_count == 1

    def test_the_listing_counts(self, synth, synth_census):
        _folder, manifest = synth
        units = len(manifest["documents"])
        assert (synth_census.listed, synth_census.matched, synth_census.not_pdf_or_archive,
                synth_census.units, synth_census.found) == (units + 1, units + 1, 1, units,
                                                            units)

    def test_the_counts(self, synth, synth_census):
        _folder, manifest = synth
        counts = synth_census.counts()
        assert counts["documents_opened"] == len(opened_docs(manifest))
        assert counts["in_archives"] == 3
        assert counts["will_not_open"] == 2 and counts["refused"] == 1
        assert counts["over_size_limit"] == 0 and counts["documents_cut_by_limit"] == 0
        assert counts["pages"] == counts["pages_within_limit"]

    def test_a_page_limit_counts_what_it_cuts(self, synth, synth_census):
        _folder, manifest = synth
        lengths = [len(d["pages"]) for d in opened_docs(manifest)]
        cut = synth_census.cut(1)
        assert len(cut) == sum(1 for n in lengths if n > 1) > 0
        assert sum(d.pages_skipped(1) for d in cut) == sum(n - 1 for n in lengths)
        assert synth_census.pages(1) == len(lengths)

    def test_the_identity_is_kept_but_never_shown(self, synth, synth_census):
        folder, _manifest = synth
        text = repr(synth_census) + repr(synth_census.counts())
        for path in folder.iterdir():
            assert path.stem not in text, path.name
        assert all(identity_of(d.chain) for d in synth_census.documents)

    def test_nothing_logged_names_a_file(self, synth, tmp_path, caplog):
        folder, _manifest = synth
        caplog.set_level(logging.DEBUG)
        take_census(discover_pdfs(str(folder)), review_dir=tmp_path / "review")
        logged = "\n".join(r.getMessage() for r in caplog.records)
        assert "PDF census:" in logged
        for path in folder.iterdir():
            assert path.stem not in logged, path.name
        assert str(folder) not in logged


# ─────────────────────────────────────────────────────────── archives, limits ──
class TestArchivesAndLimits:
    def test_each_member_has_its_own_page_limit(self, tmp_path):
        source = tmp_path / "in"
        source.mkdir()
        (source / "two.zip").write_bytes(std_zip([("a.pdf", pages_pdf(3)),
                                                  ("b.pdf", pages_pdf(3, "other"))]))
        (source / "loose.pdf").write_bytes(pages_pdf(5))
        census = take_census(discover_pdfs(str(source)), review_dir=tmp_path / "review")
        assert census.pages() == 11
        assert census.pages(2) == 6               # 2 + 2 + 2, not 2 for the archive
        assert len(census.cut(2)) == 3
        assert sum(d.pages_skipped(2) for d in census.cut(2)) == 5
        assert census.pages(3) == 9 and len(census.cut(3)) == 1    # N == pages: not cut

    def test_a_nested_member_is_a_document(self, tmp_path):
        source = tmp_path / "in"
        source.mkdir()
        inner = std_zip([("deep/x.pdf", pages_pdf(2))])
        (source / "outer.zip").write_bytes(std_zip([("inner.zip", inner),
                                                    ("y.pdf", pages_pdf(1))]))
        census = take_census(discover_pdfs(str(source)), review_dir=tmp_path / "review")
        docs = [d for d in census.documents if d.opened]
        assert sorted((len(d.chain), d.page_count) for d in docs) == [(2, 1), (3, 2)]
        assert all(d.in_archive for d in docs)

    def test_the_size_limit_is_exclusive(self, tmp_path):
        """A file of exactly the limit is read; one byte more is too large."""
        source = tmp_path / "in"
        source.mkdir()
        data = tiny_pdf()
        (source / "a.pdf").write_bytes(data)
        at = take_census(discover_pdfs(str(source)), review_dir=tmp_path / "r1",
                         limits=ArchiveLimits(max_member_bytes=len(data)))
        assert [d.opened for d in at.documents] == [True]
        assert not at.over_size()
        over = take_census(discover_pdfs(str(source)), review_dir=tmp_path / "r2",
                           limits=ArchiveLimits(max_member_bytes=len(data) - 1))
        (doc,) = over.documents
        assert doc.too_large and not doc.opened and doc.page_count is None
        assert len(over.over_size()) == 1
        assert not over.unopened() and not over.refusals()

    def test_a_member_over_the_limit_is_counted_as_over_size(self, tmp_path):
        source = tmp_path / "in"
        source.mkdir()
        big = pages_pdf(2)
        (source / "a.zip").write_bytes(std_zip([("big.pdf", big), ("small.pdf", tiny_pdf())]))
        census = take_census(discover_pdfs(str(source)), review_dir=tmp_path / "review",
                             limits=ArchiveLimits(max_member_bytes=len(tiny_pdf())))
        assert [d.status for d in census.over_size()] == ["member_too_large"]
        assert [d.opened for d in census.documents if d.status == "ok"] == [True]

    def test_the_work_folder_is_removed(self, tmp_path):
        source = tmp_path / "in"
        source.mkdir()
        (source / "a.zip").write_bytes(std_zip([("a.pdf", tiny_pdf())]))
        review = tmp_path / "review"
        take_census(discover_pdfs(str(source)), review_dir=review, run_id="r1",
                    limits=ArchiveLimits(spill_bytes=10))       # the member spills
        assert not (review / WORK_DIRNAME).exists()

    def test_counting_off_opens_nothing(self, tmp_path):
        source = tmp_path / "in"
        source.mkdir()
        (source / "a.pdf").write_bytes(tiny_pdf())
        census = take_census(discover_pdfs(str(source)), review_dir=tmp_path / "review",
                             count_pages=False)
        assert not census.counted and census.documents == () and census.units == 1
        assert not (tmp_path / "review").exists()

    def test_a_census_builds_no_model(self, synth, tmp_path, monkeypatch):
        import deid_lab.redaction.ocr_pii as ocr_mod

        def explode(*_args, **_kwargs):
            raise AssertionError("a model was constructed during the census")

        monkeypatch.setattr(ocr_mod.OCREngine, "__init__", explode)
        monkeypatch.setattr(ocr_mod.PIIDetector, "__init__", explode)
        folder, _ = synth
        census = take_census(discover_pdfs(str(folder)), review_dir=tmp_path / "review")
        PdfReviewConfig(review_dir=str(tmp_path / "review"),
                        input_path=str(folder)).validate(census=census)


# ─────────────────────────────────────────────────────────────── the config ──
class TestTheConfigsSide:
    def test_s3_counts_pages_only_when_asked(self, tmp_path):
        s3 = PdfReviewConfig(review_dir=str(tmp_path), input_path="s3://b/p/")
        assert s3.counts_pages is False
        assert PdfReviewConfig(review_dir=str(tmp_path), input_path="s3://b/p/",
                               census_s3=True).counts_pages is True
        assert PdfReviewConfig(review_dir=str(tmp_path), input_path=str(tmp_path)
                               ).counts_pages is True

    def test_the_archive_limits_carry_the_file_limit(self, tmp_path):
        cfg = PdfReviewConfig(review_dir=str(tmp_path), max_file_bytes=1234)
        assert cfg.archive_limits.max_member_bytes == 1234
        assert cfg.archive_limits.max_depth == ArchiveLimits().max_depth

    def test_the_estimate_constants(self):
        assert ESTIMATE_SECONDS_PER_PAGE == (15, 60, 135)


# ─────────────────────────────────────────────────────── checks 15 to 19 ──
def doc(pages=None, *, opened=True, status="ok", error=None, too_large=False,
        in_archive=False):
    chain = ("x.zip", "m.pdf") if in_archive else ("x.pdf",)
    return DocumentCensus(chain=chain, positions=(0,) * len(chain), status=status,
                          in_archive=in_archive, too_large=too_large,
                          opened=opened and error is None and status == "ok" and not too_large,
                          error_kind=error, page_count=pages if opened else None)


def census(*documents, listed=10, matched=10, not_pdf=0, units=None, counted=True):
    return Census(counted=counted, listed=listed, matched=matched,
                  not_pdf_or_archive=not_pdf,
                  units=len(documents) if units is None else units,
                  documents=tuple(documents))


@pytest.fixture
def cfg(tmp_path):
    source = tmp_path / "in"
    source.mkdir()

    def make(**overrides):
        kwargs = dict(review_dir=str(tmp_path / "review"), input_path=str(source))
        kwargs.update(overrides)
        return PdfReviewConfig(**kwargs)
    return make


class TestCheck15EmptySelection:
    @pytest.mark.parametrize("listed, matched, not_pdf, says", [
        (0, 0, 0, "nothing was listed"),
        (12, 0, 0, "path_filter kept none of the 12"),
        (12, 5, 5, "none of the 5 name(s) kept is a PDF"),
        (12, 5, 2, "kept none of the 3 PDF(s) and archive(s) found"),
    ])
    def test_it_says_which_step_left_nothing(self, cfg, listed, matched, not_pdf, says):
        report = cfg().validate(census=census(listed=listed, matched=matched,
                                              not_pdf=not_pdf, units=0))
        assert checks(report, ERROR) == ["empty-selection"]
        assert says in report.findings[0].message

    def test_it_runs_without_counting_too(self, cfg):
        report = cfg().validate(census=census(listed=0, matched=0, units=0, counted=False))
        assert checks(report) == ["empty-selection", "census-skipped"]

    def test_a_selection_is_clean(self, cfg):
        assert checks(cfg().validate(census=census(doc(1)))) == ["run-time-estimate"]


class TestCheck16Size:
    def test_over_size_is_a_warning_with_a_count(self, cfg):
        report = cfg().validate(census=census(
            doc(1), doc(too_large=True, opened=False),
            doc(status="member_too_large", opened=False, in_archive=True)))
        (finding,) = [f for f in report.findings if f.check == "documents-over-size-limit"]
        assert finding.level == WARN
        assert "2 document(s)" in finding.message and "1 of them in archives" in finding.message
        assert "documents-will-not-open" not in checks(report)


class TestCheck17PageLimit:
    def test_it_counts_documents_cut_and_pages_skipped(self, cfg):
        report = cfg(max_pages_per_document=3).validate(
            census=census(doc(10), doc(3), doc(4), doc(1, in_archive=True)))
        (finding,) = [f for f in report.findings if f.check == "page-limit-cuts-documents"]
        assert finding.level == WARN
        assert "cuts 2 document(s)" in finding.message
        assert "8 page(s) will not be read" in finding.message

    def test_no_limit_or_nothing_cut_says_nothing(self, cfg):
        assert "page-limit-cuts-documents" not in checks(
            cfg().validate(census=census(doc(10))))
        assert "page-limit-cuts-documents" not in checks(
            cfg(max_pages_per_document=10).validate(census=census(doc(10))))


class TestCheck18Estimate:
    def test_it_is_a_range_with_and_without_the_limit(self, cfg):
        report = cfg(max_pages_per_document=2).validate(
            census=census(doc(100), doc(1), doc(2, in_archive=True)))
        (finding,) = [f for f in report.findings if f.check == "run-time-estimate"]
        assert finding.level == INFO
        low, typical, high = ESTIMATE_SECONDS_PER_PAGE
        within, full = 5, 103
        assert f"estimate: {within} page(s), {within * low / 3600:,.1f} h to " \
               f"{within * high / 3600:,.1f} h" in finding.message
        assert f"without the page limit: {full} page(s), {full * low / 3600:,.1f} h to " \
               f"{full * high / 3600:,.1f} h (typically {full * typical / 3600:,.1f} h)" \
               in finding.message

    def test_without_a_limit_there_is_one_figure(self, cfg):
        report = cfg().validate(census=census(doc(3600)))
        (finding,) = [f for f in report.findings if f.check == "run-time-estimate"]
        assert "3,600 page(s), 15.0 h to 135.0 h (typically 60.0 h)" in finding.message
        assert "without the page limit" not in finding.message

    def test_no_image_scan_no_estimate(self, cfg):
        report = cfg(image_scan=False).validate(census=census(doc(3)))
        assert "run-time-estimate" not in checks(report)


class TestCheck19WillNotOpen:
    def test_failures_and_refusals_are_counted_by_kind(self, cfg):
        report = cfg().validate(census=census(
            doc(2), doc(error="encrypted", opened=False), doc(error="corrupt", opened=False),
            doc(error="corrupt", opened=False), doc(status="not_pdf", opened=False)))
        (finding,) = [f for f in report.findings if f.check == "documents-will-not-open"]
        assert finding.level == WARN
        assert "3 document(s) won't open (corrupt 2, encrypted 1)" in finding.message
        assert "1 item(s) were refused before opening (not_pdf 1)" in finding.message

    def test_on_the_synthetic_sets(self, cfg, synth_census):
        report = cfg().validate(census=synth_census)
        assert checks(report) == ["run-time-estimate", "documents-will-not-open"]


class TestS3WithoutACensus:
    def test_only_the_note_and_check_15(self, cfg):
        report = cfg(input_path="s3://bucket/p/").validate(
            census=census(units=4, counted=False))
        assert checks(report) == ["census-skipped"]
        assert report.findings[0].level == INFO
        assert "census_s3=False" in report.findings[0].message


class TestNoNamesInTheReport:
    def test_the_report_names_no_file(self, synth, synth_census, cfg):
        folder, _ = synth
        text = cfg(max_pages_per_document=1).validate(census=synth_census).summary()
        assert "documents-will-not-open" in text
        for path in folder.iterdir():
            assert path.stem not in text
        assert not re.search(r"\.pdf|\.zip|\.tar", text)
