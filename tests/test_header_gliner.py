"""GLiNER over the free text left in a DICOM header -- ``header_gliner``.

Operator, 2026-12-01: the values of an explicit list of free-text tags are
read by GLiNER, with the run's own labels and threshold, and every entity is
replaced by its label in square brackets::

    "John Smith came to the office on 12/11/2026"
        -> "[name] came to the office on [date]"

    --header-gliner / --header-gliner-add-tags / --header-gliner-skip-tags
        -> RunConfig -> BatchPipeline -> DICOMProcessor
        -> header_gliner.scan_dataset -> PIIDetector.gliner_entities

What matters most, each with its own class:

* **Off by default, and byte-identical when off** -- and when on and
  nothing is found, because a value is written back only on a finding.
* **PatientID and PatientName are never scanned**: the ID lookup writes the
  masked ID into exactly those two. Adding either is refused, by preflight
  and when the processor is built.
* **After the recipe**: a blanked or removed tag is never read.
* **The audit carries tags, labels and counts -- never text.**

No model loads here except in the one ``models`` test at the bottom: GLiNER
is :class:`LabelGliner`, which finds fixed phrases and, like the real model,
only within its word window.
"""
from __future__ import annotations

import dataclasses
import io
import json
import re
from pathlib import Path

import pydicom
import pytest
from click.testing import CliRunner
from pydicom.dataset import Dataset
from pydicom.sequence import Sequence

from conftest import dataset_bytes, make_dataset, recipe_with
from deid_lab import cli
from deid_lab.audit.logger import AuditLogger
from deid_lab.findings import ERROR, WARN
from deid_lab.pipeline.batch import BatchPipeline
from deid_lab.processors import dicom as dicom_mod
from deid_lab.processors import header_gliner as hg
from deid_lab.processors.dicom import DICOMProcessor
from deid_lab.redaction.ocr_pii import GLINER_LABELS, GLINER_MAX_WORDS, PiiSpan
from deid_lab.runner import config as config_mod
from deid_lab.runner.config import PIPELINE_FIELDS, RunConfig
from deid_lab.types import HeaderMode, Recipe
from test_find_pii import _detector

ROOT = Path(__file__).resolve().parents[1]
RECIPE = ROOT / "recipes" / "example_recipe.dicom"
WORD = re.compile(r"\w+(?:[-_]\w+)*|\S")

SENTENCE = "John Smith came to the office on 12/11/2026"
MASKED = "[name] came to the office on [date]"
FOUND = {"John Smith": "name", "12/11/2026": "date", "DOE": "name",
         "PT001234": "medical record number", "BLIND_0001": "id",
         "Bartholomew": "medical record number"}


# ──────────────────────────────────────────────────────────────── the stub ──
class LabelGliner:
    """Stands in for GLiNER. Finds the **first** occurrence of each phrase in
    *found* as its label -- if that label was asked for -- and, like the real
    model, nothing past its word window. Records every call. ``explicit``
    maps a whole text to its predictions verbatim."""

    def __init__(self, found=None, raises=None, explicit=None, limit=GLINER_MAX_WORDS):
        self.found = dict(FOUND if found is None else found)
        self.raises, self.explicit, self.limit = raises, dict(explicit or {}), limit
        self.calls = []

    def inference(self, texts, labels, threshold=0.5, batch_size=8, **_kw):
        self.calls.append({"texts": list(texts), "labels": list(labels),
                           "threshold": threshold})
        if self.raises is not None:
            raise self.raises
        return [self._one(t, labels) for t in texts]

    def _one(self, text, labels):
        if text in self.explicit:
            return [dict(p) for p in self.explicit[text]]
        words = list(WORD.finditer(text))
        visible = text[: words[self.limit - 1].end()] if len(words) > self.limit else text
        out = []
        for phrase, label in self.found.items():
            at = visible.find(phrase)
            if at >= 0 and label in labels:
                out.append({"start": at, "end": at + len(phrase), "text": phrase,
                            "label": label, "score": 0.9})
        return sorted(out, key=lambda p: p["start"])

    @property
    def texts_seen(self):
        return [t for call in self.calls for t in call["texts"]]


class Models:
    """``dicom.PIIDetector`` replaced: every detector the processor builds is a
    real PIIDetector with :class:`LabelGliner` as its model."""

    def __init__(self, monkeypatch):
        self.model = LabelGliner()
        self.built = []
        monkeypatch.setattr(dicom_mod, "PIIDetector", self._build)

    def _build(self, **kwargs):
        self.built.append(kwargs)
        return _detector(self.model, gliner_labels=kwargs.get("gliner_labels"),
                         gliner_threshold=kwargs.get("gliner_threshold"))


@pytest.fixture
def models(monkeypatch):
    return Models(monkeypatch)


def _ds(**extra):
    return make_dataset(extra=extra)


def run(ds, recipe=None, **kw):
    """``(audit, output dataset or None, output bytes or None)``."""
    kw.setdefault("header_gliner", True)
    processor = DICOMProcessor(recipe or Recipe(), enable_ocr=False, **kw)
    audit, data = processor.process_bytes(dataset_bytes(ds), "f.dcm")
    return audit, (pydicom.dcmread(io.BytesIO(data)) if data else None), data


# ──────────────────────────────────────────────────────────── the tag list ──
class TestTheShippedList:
    def test_it_holds_the_294_tags(self):
        rows = hg.load_header_scan_tags()
        assert len(rows) == 294
        assert len({str(r.spec) for r in rows}) == 294

    def test_it_says_where_it_comes_from(self):
        text = hg.HEADER_SCAN_TAGS_FILE.read_text(encoding="utf-8")
        comment = "".join(line for line in text.splitlines(True) if line.startswith("#"))
        assert "PS3.15 2026e" in comment and "Table E.1-1" in comment
        assert "Clean Descriptors" in comment and "Basic Profile" in comment
        header = next(line for line in text.splitlines() if not line.startswith("#"))
        assert header == "tag,keyword,name,vr,group"

    def test_patient_id_and_name_are_not_in_it(self):
        rows = hg.load_header_scan_tags()
        assert not [r for r in rows if r.spec.matches(0x00100020) or r.spec.matches(0x00100010)]
        assert not {"PatientID", "PatientName"} & {r.keyword for r in rows}

    def test_a_list_naming_patient_id_is_refused(self, tmp_path):
        bad = tmp_path / "list.csv"
        bad.write_text('tag,keyword,name,vr,group\n"(0010,0020)",PatientID,Patient ID,LO,x\n',
                       encoding="utf-8")
        with pytest.raises(ValueError):
            hg.load_header_scan_tags(str(bad))

    def test_keywords_agree_with_the_dictionary(self):
        for row in hg.load_header_scan_tags():
            if row.keyword:
                assert hg.parse_tag(row.keyword) == row.spec, row

    def test_newer_tags_have_no_keyword_and_are_matched_by_number(self):
        newer = [r for r in hg.load_header_scan_tags() if not r.keyword]
        assert len(newer) == 9 and all(r.vr == "" for r in newer)
        assert hg.HeaderTagSet().scans(0x00100016)            # Pronoun Comment

    def test_the_repeating_groups(self):
        tags = hg.HeaderTagSet()
        for group in (0x6000, 0x6002, 0x601E):
            assert tags.scans((group << 16) | 0x0022)          # OverlayDescription
        assert tags.scans(0x5004200E)                          # AudioComments
        assert not tags.scans(0x60030022)                      # odd: private
        assert not tags.scans(0x61000022)                      # another family

    def test_it_ships_with_the_package(self):
        assert "data/*.csv" in (ROOT / "pyproject.toml").read_text(encoding="utf-8")
        assert "deid_lab/data" in (ROOT / "MANIFEST.in").read_text(encoding="utf-8")
        # *.csv is gitignored (a run's CSVs are patient data); this one path
        # is let back in, or the list would never reach the repository.
        assert "!deid_lab/data/header_scan_tags.csv" in (ROOT / ".gitignore").read_text(
            encoding="utf-8").splitlines()


class TestParsingATag:
    @pytest.mark.parametrize("form", ["StudyDescription", "(0008,1030)", "00081030",
                                      "(0008, 1030)", " (0008,1030) ", "( 0008 , 1030 )"])
    def test_every_documented_form(self, form):
        assert hg.parse_tag(form) == hg.TagSpec(0x00081030)

    def test_hex_is_case_blind(self):
        assert hg.parse_tag("(0008,103e)") == hg.parse_tag("(0008,103E)")

    @pytest.mark.parametrize("form", ["(60XX,0022)", "60xx0022", "OverlayDescription"])
    def test_a_repeating_group(self, form):
        spec = hg.parse_tag(form)
        assert spec.repeating and str(spec) == "(60XX,0022)"
        assert spec.matches(0x60020022) and not spec.matches(0x60020023)

    @pytest.mark.parametrize("bad", ["", "  ", None, 3, "NotAKeyword", "(0008,103)",
                                     "0008-1030", "(GGGG,0010)", "Study Description",
                                     "0008,1030", "(00081030)", "(0008,1030"])
    def test_anything_else_is_refused(self, bad):
        """``gggg,eeee`` without parentheses is not a form: a comma separates
        tags on the command line, so it would read as two."""
        with pytest.raises(ValueError):
            hg.parse_tag(bad)

    @pytest.mark.parametrize("bad", ["PatientID", "PatientName", "(0010,0020)",
                                     "00100010", "(0010, 0010)", "(00XX,0010)"])
    def test_adding_patient_id_or_name_is_refused(self, bad):
        with pytest.raises(ValueError, match="never scanned"):
            hg.check_header_tags((bad,), adding=True)

    @pytest.mark.parametrize("bad", ["(0009,1010)", "StudyDate", "PatientBirthDate",
                                     "ReferencedImageSequence"])
    def test_adding_a_private_or_non_text_tag_is_refused(self, bad):
        with pytest.raises(ValueError):
            hg.check_header_tags((bad,), adding=True)

    def test_keywords_are_case_sensitive_so_a_lowercase_one_is_refused(self):
        with pytest.raises(ValueError):
            hg.check_header_tags(("patientid",), adding=True)

    def test_skipping_patient_id_is_harmless(self):
        assert hg.check_header_tags(("PatientID",), adding=False) == (hg.TagSpec(0x00100020),)

    @pytest.mark.parametrize("adding", [True, False])
    def test_a_bare_string_is_refused(self, adding):
        with pytest.raises(ValueError):
            hg.check_header_tags("StudyDescription", adding=adding)


class TestTheTagSet:
    def test_the_defaults(self):
        tags = hg.HeaderTagSet()
        assert tags.scans(0x00081030)                          # StudyDescription
        assert not tags.scans(0x00181020)                      # SoftwareVersions
        assert not tags.scans(0x00100020) and not tags.scans(0x00100010)
        assert not tags.scans(0x00091010)                      # private

    def test_added_and_skipped(self):
        tags = hg.HeaderTagSet(add=("SoftwareVersions",), skip=("StudyDescription",))
        assert tags.scans(0x00181020) and not tags.scans(0x00081030)

    def test_skip_wins_over_add(self):
        assert not hg.HeaderTagSet(add=("SoftwareVersions",),
                                   skip=("(0018,1020)",)).scans(0x00181020)

    def test_skipping_one_group_of_a_family(self):
        tags = hg.HeaderTagSet(skip=("(6002,0022)",))
        assert not tags.scans(0x60020022) and tags.scans(0x60000022)

    def test_patient_id_cannot_be_added(self):
        with pytest.raises(ValueError, match="never scanned"):
            hg.HeaderTagSet(add=("PatientID",))

    def test_never_scanned_even_if_a_list_names_them(self):
        """The loader refuses such a list; this is the guard behind it."""
        listed = [hg.ListedTag(hg.parse_tag(t), "", "", "", "test")
                  for t in ("(0010,0020)", "(0010,0010)", "(00XX,0010)", "StudyDescription")]
        tags = hg.HeaderTagSet(listed=listed)
        assert not tags.scans(0x00100020) and not tags.scans(0x00100010)
        assert tags.scans(0x00081030) and tags.scans(0x00200010)


# ────────────────────────────────────────────────────────────── the masking ──
def _span(start, end, label):
    return PiiSpan(label, start, end, "gliner", 0.9)


class TestMasking:
    def test_the_operators_example(self):
        spans = [_span(0, 10, "name"), _span(33, 43, "date")]
        assert hg.mask_text(SENTENCE, spans)[0] == MASKED

    def test_the_label_is_used_exactly_as_given(self):
        text = "born 04/18/1996"
        assert hg.mask_text(text, [_span(5, 15, "date of birth")])[0] == "born [date of birth]"

    def test_the_same_text_elsewhere_is_masked_too(self):
        text = "Smith saw Smith, then Smith again"
        masked, chosen = hg.mask_text(text, [_span(0, 5, "name")])
        assert masked == "[name] saw [name], then [name] again"
        assert len(chosen) == 3

    def test_but_not_inside_a_longer_word(self):
        assert hg.mask_text("Al met Alpha", [_span(0, 2, "name")])[0] == "[name] met Alpha"
        assert hg.mask_text("Ray met DeRay", [_span(0, 3, "name")])[0] == "[name] met DeRay"
        assert hg.mask_text("Al, Al.", [_span(0, 2, "name")])[0] == "[name], [name]."

    def test_the_longer_of_two_overlapping_spans_wins(self):
        text = "Mount Sinai Hospital"
        masked, chosen = hg.mask_text(text, [_span(0, 11, "name"), _span(6, 20, "address")])
        assert masked == "Mount [address]"
        assert chosen == [(6, 20, "address")]

    def test_a_span_inside_another_loses(self):
        text = "John Smith Jr"
        assert hg.mask_text(text, [_span(0, 4, "name"), _span(0, 13, "name")])[0] == "[name]"

    def test_equal_length_overlaps_keep_the_earlier(self):
        assert hg.mask_text("abcdef", [_span(2, 5, "b"), _span(0, 3, "a")])[0] == "[a]def"

    def test_a_repeat_overlapping_a_longer_finding_loses(self):
        """"Smith" repeats inside "Smith Clinic", which is longer, so wins."""
        text = "Smith at Smith Clinic"
        spans = [_span(0, 5, "name"), _span(9, 21, "address")]
        assert hg.mask_text(text, spans)[0] == "[name] at [address]"

    def test_no_spans_no_change(self):
        assert hg.mask_text(SENTENCE, []) == (SENTENCE, [])


# ──────────────────────────────────────────────────────────── the detector ──
class TestTheDetectorsHeaderCall:
    def test_one_call_with_the_detectors_own_labels_and_threshold(self):
        model = LabelGliner()
        d = _detector(model, gliner_labels=("name", "date"), gliner_threshold=0.42)
        out = d.gliner_entities([SENTENCE, "nothing here", "seen by John Smith"])
        (call,) = model.calls
        assert call["labels"] == ["name", "date"] and call["threshold"] == 0.42
        assert [[(s.start, s.end, s.label) for s in spans] for spans in out] == [
            [(0, 10, "name"), (33, 43, "date")], [], [(8, 18, "name")]]

    def test_the_default_labels_are_the_27(self):
        model = LabelGliner()
        _detector(model).gliner_entities([SENTENCE])
        assert model.calls[0]["labels"] == list(GLINER_LABELS)

    def test_blank_and_repeated_texts_are_not_sent_twice(self):
        model = LabelGliner()
        out = _detector(model).gliner_entities([SENTENCE, "  ", SENTENCE])
        assert model.texts_seen == [SENTENCE]
        assert out[0] == out[2] and out[1] == ()

    def test_a_long_value_is_chunked_and_offsets_map_back(self):
        words = ["routine"] * 500
        words[450:452] = ["John", "Smith"]
        text = " ".join(words)
        model = LabelGliner()
        (spans,) = _detector(model).gliner_entities([text])
        assert len(model.calls) == 1 and len(model.calls[0]["texts"]) > 1
        assert [text[s.start:s.end] for s in spans] == ["John Smith"]

    def test_it_raises_rather_than_reporting_nothing(self):
        d = _detector(LabelGliner(raises=RuntimeError("boom")))
        with pytest.raises(RuntimeError):
            d.gliner_entities([SENTENCE])

    def test_it_needs_gliner(self):
        from deid_lab.redaction.ocr_pii import PIIDetector

        with pytest.raises(RuntimeError):
            PIIDetector(use_gliner=False).gliner_entities([SENTENCE])

    def test_the_pdf_call_is_unchanged(self):
        model = LabelGliner()
        _detector(model, gliner_labels=("name",), gliner_threshold=0.9).find_pii(SENTENCE)
        assert model.calls[0]["labels"] == list(GLINER_LABELS)
        assert model.calls[0]["threshold"] == 0.5


# ────────────────────────────────────────────────────────── off by default ──
class TestOffByDefault:
    def test_the_default_is_off(self, models):
        processor = DICOMProcessor(Recipe(), enable_ocr=False)
        assert processor.header_gliner is False
        assert processor.header_detector is None and models.built == []

    def test_off_is_byte_identical_and_reads_nothing(self, models):
        ds = _ds(StudyDescription=SENTENCE)
        default = DICOMProcessor(Recipe(), enable_ocr=False).process_bytes(
            dataset_bytes(ds), "f.dcm")
        off = run(ds, header_gliner=False)
        assert default[1] == off[2]
        assert off[1].StudyDescription == SENTENCE
        assert models.model.calls == [] and default[0].header_gliner == {}

    def test_on_with_nothing_found_is_byte_identical_to_off(self, models):
        models.model.found = {}
        ds = _ds(StudyDescription=SENTENCE, ImageComments="plain words",
                 AdmittingDiagnosesDescription=["a", "b"])
        on, off = run(ds), run(ds, header_gliner=False)
        assert on[2] == off[2]
        assert on[0].header_gliner["values_scanned"] == 4
        assert on[0].header_gliner["values_rewritten"] == 0


# ─────────────────────────────────────────────────────────────── redaction ──
class TestRedaction:
    def test_the_operators_example_end_to_end(self, models):
        audit, out, _ = run(_ds(StudyDescription=SENTENCE))
        assert out.StudyDescription == MASKED
        assert audit.success and audit.header_gliner["values_rewritten"] == 1

    def test_only_the_value_with_a_finding_changes(self, models):
        audit, out, _ = run(_ds(StudyDescription=SENTENCE, SeriesDescription="knee"))
        assert out.SeriesDescription == "knee"

    def test_the_runs_labels_and_threshold_are_used(self, models):
        run(_ds(StudyDescription=SENTENCE), gliner_labels=("date",), gliner_threshold=0.7)
        assert models.built[0]["gliner_labels"] == ("date",)
        assert models.built[0]["gliner_threshold"] == 0.7
        assert models.model.calls[0]["labels"] == ["date"]
        assert models.model.calls[0]["threshold"] == 0.7

    def test_a_label_not_asked_for_is_not_masked(self, models):
        _, out, _ = run(_ds(StudyDescription=SENTENCE), gliner_labels=("date",))
        assert out.StudyDescription == "John Smith came to the office on [date]"

    def test_repeated_text_in_one_value(self, models):
        _, out, _ = run(_ds(ImageComments="John Smith called; John Smith left"))
        assert out.ImageComments == "[name] called; [name] left"

    def test_overlapping_predictions_keep_the_longer(self, models):
        text = "Mount Sinai Hospital"
        models.model.explicit = {text: [
            {"start": 0, "end": 11, "label": "name", "score": 0.6},
            {"start": 6, "end": 20, "label": "address", "score": 0.7}]}
        _, out, _ = run(_ds(StudyDescription=text))
        assert out.StudyDescription == "Mount [address]"

    def test_multi_valued_per_value(self, models):
        ds = _ds(AdmittingDiagnosesDescription=["knee pain", "seen by John Smith", "x"])
        audit, out, _ = run(ds)
        assert list(out.AdmittingDiagnosesDescription) == ["knee pain", "seen by [name]", "x"]
        assert {"knee pain", "seen by John Smith", "x"} <= set(models.model.texts_seen)
        assert audit.header_gliner["values_scanned"] == 3
        assert audit.header_gliner["values_rewritten"] == 1

    def test_a_long_value_is_chunked(self, models):
        words = ["routine"] * 500
        words[450:452] = ["John", "Smith"]
        _, out, _ = run(_ds(ImageComments=" ".join(words)))
        assert "John Smith" not in out.ImageComments and "[name]" in out.ImageComments

    def test_one_batched_call_per_file(self, models):
        ds = _ds(StudyDescription=SENTENCE, ImageComments="seen by John Smith",
                 SeriesDescription="knee", AdmittingDiagnosesDescription=["a", "b"])
        run(ds)
        (call,) = models.model.calls
        assert len(call["texts"]) == 5

    def test_a_file_with_nothing_to_scan_makes_no_call(self, models):
        audit, _, _ = run(_ds())
        assert models.model.calls == [] and audit.header_gliner["values_scanned"] == 0

    def test_added_and_skipped_tags(self, models):
        ds = _ds(StudyDescription=SENTENCE, SoftwareVersions="John Smith build")
        _, out, _ = run(ds, header_gliner_add_tags=("SoftwareVersions",),
                        header_gliner_skip_tags=("StudyDescription",))
        assert out.SoftwareVersions == "[name] build"
        assert out.StudyDescription == SENTENCE
        assert SENTENCE not in models.model.texts_seen

    def test_an_unlisted_tag_is_not_read(self, models):
        _, out, _ = run(_ds(SoftwareVersions="John Smith build"))
        assert out.SoftwareVersions == "John Smith build" and models.model.calls == []

    def test_a_repeating_group_tag(self, models):
        ds = _ds()
        ds.add_new(0x60020022, "LO", "drawn by John Smith")
        _, out, _ = run(ds)
        assert out[0x60020022].value == "drawn by [name]"

    def test_private_tags_and_sequence_items_are_not_read(self, models):
        ds = _ds()
        ds.add_new(0x00090010, "LO", "ACME")
        ds.add_new(0x00091010, "LO", "John Smith")
        item = Dataset()
        item.StudyDescription = "John Smith"
        ds.ReferencedStudySequence = Sequence([item])
        _, out, _ = run(ds)
        assert models.model.texts_seen == []
        assert out[0x00091010].value == "John Smith"
        assert out.ReferencedStudySequence[0].StudyDescription == "John Smith"


class TestUnknownVR:
    def _with_un(self, raw):
        ds = _ds()
        ds.add_new(0x00100016, "UN", raw)              # Pronoun Comment: newer tag
        return ds

    def test_un_that_decodes_as_text_is_read_and_rewritten(self, models):
        audit, out, _ = run(self._with_un(b"seen by John Smith "))
        assert out[0x00100016].value.rstrip(b"\x00 ") == b"seen by [name]"

    def test_un_over_the_cap_is_not_read(self, models):
        raw = (b"John Smith " * 1000)[: hg.UN_TEXT_CAP + 2]
        audit, out, _ = run(self._with_un(raw))
        assert models.model.calls == []
        assert audit.header_gliner["skipped"] == {"un_too_large": 1}
        assert out[0x00100016].value == raw

    def test_un_at_the_cap_is_read(self, models):
        raw = b"John Smith".ljust(hg.UN_TEXT_CAP, b" ")
        run(self._with_un(raw))
        assert len(models.model.calls) == 1

    def test_un_that_is_not_text_is_not_read(self, models):
        raw = b"\xff\xfe\x00\x01\x02\x03"
        audit, out, _ = run(self._with_un(raw))
        assert models.model.calls == []
        assert audit.header_gliner["skipped"] == {"un_not_text": 1}
        assert out[0x00100016].value == raw

    def test_decode_un(self):
        assert hg.decode_un(b"abc\x00") == "abc"
        assert hg.decode_un(b"line\r\nnext\t") == "line\r\nnext\t"
        assert hg.decode_un(b"\x07bell") is None
        assert hg.decode_un("café".encode("utf-8")) == "café"


# ───────────────────────────────────────────────── PatientID / PatientName ──
class TestPatientIdAndNameAreNeverScanned:
    def test_even_when_gliner_would_flag_them(self, models):
        ds = _ds(StudyDescription=SENTENCE)                   # PatientID PT001234, DOE^JANE
        _, out, _ = run(ds)
        assert out.PatientID == "PT001234" and str(out.PatientName) == "DOE^JANE"
        assert not {"PT001234", "DOE^JANE"} & set(models.model.texts_seen)

    def test_even_when_the_list_itself_names_them(self, models, monkeypatch):
        listed = tuple(hg.ListedTag(hg.parse_tag(t), "", "", "", "test")
                       for t in ("PatientID", "PatientName", "StudyDescription"))
        monkeypatch.setattr(hg, "load_header_scan_tags", lambda path=None: listed)
        _, out, _ = run(_ds(StudyDescription=SENTENCE))
        assert models.model.texts_seen == [SENTENCE]
        assert out.PatientID == "PT001234" and str(out.PatientName) == "DOE^JANE"

    def test_the_masked_id_from_the_lookup_is_left_as_written(self, models):
        ds = _ds(StudyDescription=SENTENCE)
        _, out, _ = run(ds, lookup_table_dict={"PT001234": "BLIND_0001"})
        assert out.PatientID == "BLIND_0001" and str(out.PatientName) == "BLIND_0001"
        assert "BLIND_0001" not in models.model.texts_seen

    @pytest.mark.parametrize("tag", ["PatientID", "PatientName", "(0010,0020)", "00100010"])
    def test_adding_them_is_refused_when_the_processor_is_built(self, models, tag):
        with pytest.raises(ValueError, match="never scanned"):
            DICOMProcessor(Recipe(), enable_ocr=False, header_gliner=True,
                           header_gliner_add_tags=(tag,))

    def test_refused_even_with_the_scan_off(self, models):
        with pytest.raises(ValueError):
            DICOMProcessor(Recipe(), enable_ocr=False, header_gliner_add_tags=("PatientID",))


# ────────────────────────────────────────────────────── after the recipe ──
class TestTheRecipeComesFirst:
    def test_a_blanked_tag_is_not_read(self, models):
        ds = _ds(StudyDescription=SENTENCE, ImageComments="seen by John Smith")
        _, out, _ = run(ds, recipe=recipe_with(blank=("StudyDescription",)))
        assert SENTENCE not in models.model.texts_seen
        assert "seen by John Smith" in models.model.texts_seen
        assert out.StudyDescription in ("", None)

    def test_a_removed_tag_is_not_read(self, models):
        ds = _ds(ImageComments="seen by John Smith")
        _, out, _ = run(ds, recipe=recipe_with(remove=("00204000",)))
        assert models.model.calls == [] and "ImageComments" not in out


# ──────────────────────────────────────────────────────────── review mode ──
class TestReviewModeChangesNothing:
    def test_findings_are_recorded_and_nothing_is_written(self, models):
        ds = _ds(StudyDescription=SENTENCE)
        audit, out, _ = run(ds, header_mode=HeaderMode.REVIEW)
        assert out.StudyDescription == SENTENCE
        record = audit.header_gliner
        assert record["mode"] == "review" and record["values_rewritten"] == 0
        assert {(f["keyword"], f["label"]) for f in record["findings"]} == {
            ("StudyDescription", "name"), ("StudyDescription", "date")}

    def test_review_reports_what_redact_would_after_the_recipe(self, models):
        ds = _ds(StudyDescription=SENTENCE, ImageComments="seen by John Smith")
        audit, out, _ = run(ds, recipe=recipe_with(blank=("StudyDescription",)),
                            header_mode=HeaderMode.REVIEW)
        assert out.StudyDescription == SENTENCE              # review blanks nothing
        assert SENTENCE not in models.model.texts_seen       # ...but reports as if
        assert {f["keyword"] for f in audit.header_gliner["findings"]} == {"ImageComments"}

    def test_header_mode_off_does_no_scan(self, models):
        audit, out, _ = run(_ds(StudyDescription=SENTENCE), header_mode=HeaderMode.OFF)
        assert models.built == [] and audit.header_gliner == {}
        assert out.StudyDescription == SENTENCE


# ─────────────────────────────────────────────────────────────── the audit ──
class TestTheAuditCarriesNoText:
    def test_tags_labels_and_counts(self, models):
        ds = _ds(StudyDescription=SENTENCE, ImageComments="John Smith; John Smith")
        audit, _, _ = run(ds)
        assert audit.header_gliner["findings"] == [
            {"tag": "(0008,1030)", "keyword": "StudyDescription", "label": "date", "count": 1},
            {"tag": "(0008,1030)", "keyword": "StudyDescription", "label": "name", "count": 1},
            {"tag": "(0020,4000)", "keyword": "ImageComments", "label": "name", "count": 2},
        ]
        assert audit.header_gliner["values_with_findings"] == 2

    def test_no_value_or_span_text_reaches_the_audit_file(self, models):
        ds = _ds(StudyDescription=SENTENCE, ImageComments="seen by Bartholomew")
        audit, _, _ = run(ds, header_mode=HeaderMode.REVIEW)
        record = json.dumps(audit.header_gliner)
        line = json.dumps(AuditLogger._audit_to_dict(audit))
        for text in ("John", "Smith", "12/11/2026", "Bartholomew", "office", "seen by"):
            assert text not in record
        assert "header_gliner" in json.loads(line)

    def test_a_masked_value_over_its_vr_limit_is_cut_and_recorded(self, models):
        audit, out, _ = run(_ds(StationName="Bartholomew"))  # SH: 16 characters
        # 16 characters; the cut ends in a space, which DICOM pads and drops.
        assert out.StationName == "[medical record number]"[:16].rstrip()
        assert audit.header_gliner["truncated"] == [
            {"tag": "(0008,1010)", "keyword": "StationName", "vr": "SH",
             "max_length": 16, "count": 1}]

    def test_a_value_within_its_limit_is_not_cut(self, models):
        audit, out, _ = run(_ds(StudyDescription=SENTENCE))
        assert audit.header_gliner["truncated"] == []

    def test_the_field_is_on_the_record(self):
        names = {f.name for f in dataclasses.fields(dicom_mod.FileAuditLog)}
        assert "header_gliner" in names


class TestAFailureFailsTheFile:
    def test_gliner_raising_fails_the_file_without_quoting_it(self, models, tmp_path):
        models.model.raises = RuntimeError("stub failure naming John Smith")
        processor = DICOMProcessor(Recipe(), enable_ocr=False, header_gliner=True)
        target = tmp_path / "out.dcm"
        src = tmp_path / "in.dcm"
        src.write_bytes(dataset_bytes(_ds(StudyDescription=SENTENCE)))
        audit = processor.process_file(str(src), str(target))
        assert not audit.success and not target.exists()
        assert any("header GLiNER scan failed (RuntimeError)" in e for e in audit.errors)
        assert "John Smith" not in json.dumps(audit.errors)

    def test_gliner_that_did_not_load_is_refused_at_construction(self, monkeypatch):
        from deid_lab.redaction.ocr_pii import PIIDetector

        monkeypatch.setattr(dicom_mod, "PIIDetector",
                            lambda **kw: PIIDetector(use_gliner=False))
        with pytest.raises(RuntimeError, match="GLiNER"):
            DICOMProcessor(Recipe(), enable_ocr=False, header_gliner=True)


class TestTheDetectorIsShared:
    def test_the_ocr_detector_is_reused(self, models, monkeypatch):
        class QuietEngine:
            def __init__(self, **_kw):
                self.enhanced_small_text = False

        monkeypatch.setattr(dicom_mod, "OCREngine", QuietEngine)
        processor = DICOMProcessor(Recipe(), enable_ocr=True, header_gliner=True)
        assert len(models.built) == 1
        assert processor.header_detector is processor.pii_detector

    def test_without_ocr_one_is_built_for_the_header(self, models):
        processor = DICOMProcessor(Recipe(), enable_ocr=False, header_gliner=True,
                                   use_gliner=False, torch_threads=3)
        (kwargs,) = models.built
        assert kwargs["use_gliner"] is True and kwargs["use_builtin_patterns"] is False
        assert kwargs["torch_threads"] == 3
        assert processor.header_detector is not None


# ───────────────────────────────────────────────────── config and preflight ──
def _cfg(**kw):
    kw.setdefault("input_path", "in")
    return RunConfig(recipe_path=str(RECIPE), **kw)


class TestTheConfigCarriesThem:
    NAMES = ("header_gliner", "header_gliner_add_tags", "header_gliner_skip_tags")

    def test_the_defaults(self):
        cfg = RunConfig(recipe_path="r.dicom")
        assert (cfg.header_gliner, cfg.header_gliner_add_tags,
                cfg.header_gliner_skip_tags) == (False, (), ())

    def test_they_are_pipeline_fields(self):
        assert set(self.NAMES) <= set(PIPELINE_FIELDS)
        kwargs = _cfg(header_gliner=True, header_gliner_add_tags=["SoftwareVersions"],
                      header_gliner_skip_tags=["StudyDescription"]).to_pipeline_kwargs()
        assert kwargs["header_gliner"] is True
        assert kwargs["header_gliner_add_tags"] == ("SoftwareVersions",)
        assert kwargs["header_gliner_skip_tags"] == ("StudyDescription",)

    def test_all_the_way_down(self, models):
        cfg = _cfg(header_gliner=True, header_gliner_add_tags=("SoftwareVersions",),
                   header_gliner_skip_tags=("ImageComments",), gliner_threshold=0.6,
                   enable_ocr=False)
        pipeline = BatchPipeline(**cfg.to_pipeline_kwargs())
        processor = pipeline.dicom_processor
        assert processor.header_gliner is True
        assert processor.header_gliner_add_tags == ("SoftwareVersions",)
        assert processor.header_gliner_skip_tags == ("ImageComments",)
        assert models.built[0]["gliner_threshold"] == 0.6


class TestPreflight:
    def _found(self, **kw):
        report = _cfg(**kw).validate(check_recipe_conformance=False)
        return {f.check: f.level for f in report.findings if "header-gliner" in f.check}

    def test_the_defaults_are_clean(self):
        assert self._found() == {}
        assert self._found(header_gliner=True) == {}

    def test_good_tags_are_clean(self):
        assert self._found(header_gliner=True,
                           header_gliner_add_tags=("SoftwareVersions", "(0018,1020)"),
                           header_gliner_skip_tags=("StudyDescription", "60xx0022")) == {}

    @pytest.mark.parametrize("bad", [("PatientID",), ("PatientName",), ("(0010,0020)",),
                                     ("NotAKeyword",), ("",), ("StudyDate",), "PatientID",
                                     ("(0009,1010)",)])
    def test_bad_add_tags_are_an_error(self, bad):
        assert self._found(header_gliner=True, header_gliner_add_tags=bad) == {
            "invalid-header-gliner-add-tags": ERROR}

    @pytest.mark.parametrize("bad", [("NotAKeyword",), ("",), ("0008-1030",), "x"])
    def test_bad_skip_tags_are_an_error(self, bad):
        assert self._found(header_gliner=True, header_gliner_skip_tags=bad) == {
            "invalid-header-gliner-skip-tags": ERROR}

    def test_patient_id_is_refused_by_name(self):
        report = _cfg(header_gliner=True, header_gliner_add_tags=("PatientID",)).validate(
            check_recipe_conformance=False)
        (finding,) = [f for f in report.findings if f.check == "invalid-header-gliner-add-tags"]
        assert "never scanned" in finding.message and "header_gliner_add_tags" in finding.message
        assert finding.remedy.endswith(".")

    def test_tags_without_the_scan_are_a_warning(self):
        assert self._found(header_gliner_add_tags=("SoftwareVersions",)) == {
            "header-gliner-tags-ignored": WARN}

    def test_the_scan_with_no_header_work_is_a_warning(self):
        assert self._found(header_gliner=True, header_mode="off") == {
            "header-gliner-without-header-work": WARN}

    def test_the_three_checks_are_registered_in_order(self):
        names = [c.__name__ for c in config_mod._CHECKS]
        at = names.index("_uid_lookup_tables_are_usable") + 1   # row 26; these are 27-29
        assert names[at:at + 3] == ["_header_gliner_add_tags_are_usable",
                                "_header_gliner_skip_tags_are_usable",
                                "_header_gliner_settings_take_effect"]


# ──────────────────────────────────────────────────────── the command line ──
class TestTheOptions:
    def _captured(self, monkeypatch, tmp_path, argv):
        captured = {}
        real = cli.RunConfig

        def spy(**kwargs):
            captured.update(kwargs)
            return real(**kwargs)

        monkeypatch.setattr(cli, "RunConfig", spy)
        monkeypatch.setattr(cli, "DeidRunner", lambda *a, **k: None)
        source = tmp_path / "in"
        source.mkdir(exist_ok=True)
        result = CliRunner().invoke(cli.cli, [
            argv[0], "--recipe", str(RECIPE), "--input", str(source),
            "--output", str(tmp_path / "out"), *argv[1:]])
        assert captured, f"the CLI built no config: {result.output}"
        return captured

    @pytest.mark.parametrize("command", ["scan", "redact"])
    def test_the_defaults(self, command, monkeypatch, tmp_path):
        got = self._captured(monkeypatch, tmp_path, [command])
        assert got["header_gliner"] is False
        assert got["header_gliner_add_tags"] == () and got["header_gliner_skip_tags"] == ()

    @pytest.mark.parametrize("command", ["scan", "redact"])
    def test_all_three(self, command, monkeypatch, tmp_path):
        got = self._captured(monkeypatch, tmp_path, [
            command, "--header-gliner",
            "--header-gliner-add-tags", "SoftwareVersions, (0018,1020),00181030",
            "--header-gliner-skip-tags", "StudyDescription"])
        assert got["header_gliner"] is True
        assert got["header_gliner_add_tags"] == ("SoftwareVersions", "(0018,1020)",
                                                 "00181030")
        assert got["header_gliner_skip_tags"] == ("StudyDescription",)

    def test_a_comma_inside_parentheses_does_not_split(self):
        assert cli.TAG_LIST.convert("(0008,1030), ( 60XX , 0022 ),Occupation", None,
                                    None) == ("(0008,1030)", "( 60XX , 0022 )", "Occupation")
        assert cli.TAG_LIST.convert("", None, None) == ("",)
        assert cli.TAG_LIST.convert(("A", "B"), None, None) == ("A", "B")

    def test_the_negative_switch(self, monkeypatch, tmp_path):
        got = self._captured(monkeypatch, tmp_path, ["redact", "--no-header-gliner"])
        assert got["header_gliner"] is False

    def test_the_help_names_the_exclusion(self):
        params = {p.name: p for p in cli.cli.commands["redact"].params}
        assert "PatientID" in params["header_gliner_add_tags"].help
        assert "GLiNER" in params["header_gliner"].help

    def test_the_pdf_review_has_no_such_option(self):
        names = {p.name for p in cli.cli.commands["pdf-review"].params}
        assert not names & {"header_gliner", "header_gliner_add_tags",
                            "header_gliner_skip_tags"}


# ──────────────────────────────────────────────────────── notebook and docs ──
def _notebook():
    return json.loads((ROOT / "examples" / "configure_and_run.ipynb").read_text(encoding="utf-8"))


class TestTheNotebook:
    def test_the_config_cell_writes_out_the_three_defaults(self):
        import ast

        source = next("".join(c["source"]) for c in _notebook()["cells"]
                      if c["cell_type"] == "code" and "RunConfig(" in "".join(c["source"]))
        call = next(n for n in ast.walk(ast.parse(source))
                    if isinstance(n, ast.Call) and getattr(n.func, "id", None) == "RunConfig")
        kw = {k.arg: k.value for k in call.keywords}
        assert ast.literal_eval(kw["header_gliner"]) is False
        assert ast.literal_eval(kw["header_gliner_add_tags"]) == ()
        assert ast.literal_eval(kw["header_gliner_skip_tags"]) == ()

    def test_the_header_review_and_the_findings_steps_show_it(self):
        cells = ["".join(c["source"]) for c in _notebook()["cells"]]
        step4 = next(i for i, s in enumerate(cells) if s.lstrip("-\n ").startswith("# 4."))
        step7 = next(i for i, s in enumerate(cells) if s.lstrip("-\n ").startswith("# 7."))
        step5 = next(i for i, s in enumerate(cells) if s.lstrip("-\n ").startswith("# 5."))
        step8 = next(i for i, s in enumerate(cells) if s.lstrip("-\n ").startswith("# 8."))
        assert any("header_gliner" in s for s in cells[step4:step5])
        assert any("audit.header_gliner" in s for s in cells[step7:step8])


class TestTheDocs:
    def test_the_changelog_counts_the_checks(self):
        text = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
        # Thirty since preflight row 30 (DEID_UID_SECRET, 2026-12-07).
        assert "thirty checks" in text and "--header-gliner" in text

    def test_the_readme_rows(self):
        text = (ROOT / "README.md").read_text(encoding="utf-8")
        for option in ("--header-gliner", "--header-gliner-add-tags",
                       "--header-gliner-skip-tags"):
            assert f"| `{option}" in text


# ─────────────────────────────────────────────────────────── the real model ──
@pytest.mark.models
def test_the_real_model_masks_a_planted_name_and_date(tmp_path):
    """Real GLiNER, synthetic text: a name and a date in StudyDescription."""
    processor = DICOMProcessor(Recipe(), enable_ocr=False, header_gliner=True)
    ds = _ds(StudyDescription=SENTENCE, SeriesDescription="knee")
    audit, data = processor.process_bytes(dataset_bytes(ds), "f.dcm")
    out = pydicom.dcmread(io.BytesIO(data))
    assert audit.success
    assert "John Smith" not in out.StudyDescription and "[name]" in out.StudyDescription
    assert "12/11/2026" not in out.StudyDescription
    assert out.PatientID == "PT001234"
    assert "Smith" not in json.dumps(audit.header_gliner)
