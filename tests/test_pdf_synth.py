"""PDF review pipeline, Phase 0 -- the synthetic generator is itself tested.

``tests/pdf_synth.py`` writes PDFs whose contents are known exactly, and a
``manifest.json`` saying what is where. Every later measurement and test of the
PDF pipeline scores itself against that manifest, so a manifest that is wrong
-- a box an inch off, a rotation recorded the wrong way round, a "hidden" text
string that was never written -- would make the pipeline look broken when it
is right, or right when it is broken. These tests check the manifest against
the files by means that do not involve OCR:

  * planted geometry is checked against pdfium's own character boxes on the
    vector page the scan was rasterised from;
  * rotation is checked by comparing renders against the upright reference
    at all four angles, not by trusting the code that rotated it;
  * metadata, annotations, attachments and encryption are read back with a
    second library (pypdf) from the one that wrote most of them.
"""
from __future__ import annotations

import io
import json
import tarfile
import zipfile

import numpy as np
import pytest

pypdfium2 = pytest.importorskip("pypdfium2")
pypdf = pytest.importorskip("pypdf")
pytest.importorskip("reportlab")

import pdf_synth  # noqa: E402  (tests/ is on sys.path, as for conftest)


@pytest.fixture(scope="module")
def corpus(tmp_path_factory):
    out = tmp_path_factory.mktemp("synth")
    manifest = pdf_synth.build_corpus(out, seed=7, profile="small")
    return out, manifest


def _docs(manifest, set_name):
    return [d for d in manifest["documents"] if d["set"] == set_name]


def _open(out, doc):
    return pypdfium2.PdfDocument(str(out / doc["file"]))


def _gray(img_array, size=(48, 48)):
    from PIL import Image

    im = Image.fromarray(img_array).convert("L").resize(size)
    a = np.asarray(im, dtype=np.float32)
    return (a - a.mean()) / (a.std() + 1e-6)


# ─────────────────────────────────────────────────────────── the manifest ──
class TestTheManifestDescribesTheFiles:
    def test_it_is_written_and_matches_the_return_value(self, corpus):
        out, manifest = corpus
        on_disk = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
        assert on_disk == manifest

    def test_every_set_is_present(self, corpus):
        _, manifest = corpus
        sets = {d["set"] for d in manifest["documents"]}
        assert sets == {"S1", "S2", "S3", "S4", "S5", "S6", "S7", "S8", "S9"}

    def test_every_listed_file_exists(self, corpus):
        out, manifest = corpus
        for d in manifest["documents"]:
            assert (out / d["file"]).is_file(), d["file"]

    def test_page_counts_match(self, corpus):
        out, manifest = corpus
        for d in manifest["documents"]:
            if d["expected_error"] or d["container"] or not d["is_pdf"]:
                continue
            assert len(_open(out, d)) == len(d["pages"]), d["file"]

    def test_pages_number_from_one(self, corpus):
        _, manifest = corpus
        for d in manifest["documents"]:
            assert [p["page"] for p in d["pages"]] == list(
                range(1, len(d["pages"]) + 1)), d["file"]


# ───────────────────────────────────────────────────── planted geometry ──
class TestPlantedBoxesAreWhereTheManifestSays:
    """The scan is a picture, so its geometry is checked on the vector page it
    was rasterised from -- pdfium reports where each character really is."""

    def test_vector_source_contains_every_planted_string(self):
        spec = pdf_synth.form_page_spec(seed=3, page=1)
        pdf_bytes, planted = pdf_synth.vector_form_pdf(spec)
        doc = pypdfium2.PdfDocument(pdf_bytes)
        text = doc[0].get_textpage().get_text_range()
        for item in planted:
            assert item["text"] in text, item

    def test_boxes_match_pdfium_character_boxes(self):
        spec = pdf_synth.form_page_spec(seed=3, page=1)
        pdf_bytes, planted = pdf_synth.vector_form_pdf(spec)
        page = pypdfium2.PdfDocument(pdf_bytes)[0]
        tp = page.get_textpage()
        full = tp.get_text_range()
        height = page.get_height()

        def glyph_box(start, text):
            boxes = [tp.get_charbox(i) for i in range(start, start + len(text))
                     if not text[i - start].isspace()]
            return (min(b[0] for b in boxes), height - max(b[3] for b in boxes),
                    max(b[2] for b in boxes), height - min(b[1] for b in boxes))

        for item in planted:
            # A value can appear more than once on a page (the patient's name
            # is in the fields and in the footer); score the nearest one.
            starts, at = [], full.find(item["text"])
            while at >= 0:
                starts.append(at)
                at = full.find(item["text"], at + 1)
            assert starts, item
            x0, y0, x1, y1 = item["bbox_pt"]
            left, top, right, bottom = min(
                (glyph_box(s, item["text"]) for s in starts),
                key=lambda g: abs(g[0] - x0) + abs(g[1] - y0))
            assert abs(x0 - left) < 1.5 and abs(x1 - right) < 1.5, item
            # The manifest box spans the font's ascent/descent; the glyph box
            # is inside it.
            assert y0 - 1.5 <= top and bottom <= y1 + 1.5, item

    def test_small_print_is_planted_at_its_stated_size(self):
        spec = pdf_synth.form_page_spec(seed=3, page=1)
        _, planted = pdf_synth.vector_form_pdf(spec)
        small = {p["kind"] for p in planted if p["font_pt"] <= 7}
        # Both a name and an ID in small print: the footer is where an MRN
        # and a name hide on a real form, and either alone is a weaker test.
        assert {"name", "mrn"} <= small, small

    def test_decoys_are_listed_separately_from_pii(self):
        spec = pdf_synth.form_page_spec(seed=3, page=1)
        _, planted = pdf_synth.vector_form_pdf(spec)
        assert any(p["kind"] == "decoy" for p in planted)
        assert any(p["kind"] == "name" for p in planted)


# ────────────────────────────────────────────────────────────── rotation ──
class TestRotationIsRecordedTheRightWayRound:
    """``displayed_rotation`` is the clockwise rotation of the content as a
    viewer shows it -- what orientation detection must find and undo. It is
    checked against the upright reference image at all four angles."""

    def _best_angle(self, rendered, upright):
        ref = _gray(upright)
        scores = {}
        for angle in (0, 90, 180, 270):
            # np.rot90 with k=-1 rotates clockwise.
            cand = np.rot90(upright, k=-(angle // 90))
            scores[angle] = float((_gray(cand) * _gray(rendered)).mean())
        del ref
        return max(scores, key=scores.get)

    @pytest.mark.parametrize("set_name", ["S2", "S3"])
    def test_rendered_pages_match_their_recorded_rotation(self, corpus, set_name):
        out, manifest = corpus
        checked = 0
        for d in _docs(manifest, set_name):
            doc = _open(out, d)
            for p in d["pages"]:
                if p["kind"] != "form":
                    continue
                upright = pdf_synth.upright_reference(p, profile="small")
                rendered = doc[p["page"] - 1].render(scale=1).to_numpy()
                assert self._best_angle(rendered, upright) == p["displayed_rotation"], (
                    d["file"], p["page"])
                checked += 1
        assert checked >= 3

    def test_s2_mixes_all_four_rotations_and_the_no_text_pages(self, corpus):
        _, manifest = corpus
        pages = [p for d in _docs(manifest, "S2") for p in d["pages"]]
        assert {p["displayed_rotation"] for p in pages if p["kind"] == "form"} == {
            0, 90, 180, 270}
        assert {"blank", "photo"} <= {p["kind"] for p in pages}

    def test_s3_uses_the_rotate_flag_and_displays_upright(self, corpus):
        out, manifest = corpus
        for d in _docs(manifest, "S3"):
            doc = _open(out, d)
            for p in d["pages"]:
                assert p["rotate_flag"] in (90, 180, 270)
                assert doc[p["page"] - 1].get_rotation() == p["rotate_flag"]
                assert p["displayed_rotation"] == 0


# ───────────────────────────────────────────────────────── the text layer ──
class TestTheTextLayer:
    def test_image_only_sets_have_no_text_layer(self, corpus):
        out, manifest = corpus
        for set_name in ("S1", "S2", "S3", "S7"):
            for d in _docs(manifest, set_name):
                doc = _open(out, d)
                for i in range(len(doc)):
                    assert doc[i].get_textpage().count_chars() == 0, d["file"]

    def test_s4_text_layer_holds_its_planted_strings(self, corpus):
        out, manifest = corpus
        for d in _docs(manifest, "S4"):
            doc = _open(out, d)
            for p in d["pages"]:
                text = doc[p["page"] - 1].get_textpage().get_text_range()
                layer = [x for x in p["planted"] if x["layer"] == "text_layer"]
                assert layer, d["file"]
                for item in layer:
                    assert item["text"] in text, (d["file"], item)

    def test_one_s4_file_hides_pii_only_in_the_text_layer(self, corpus):
        """Scan 2 must stand on its own: a string present in the text layer
        and absent from the image can only be found by reading the layer."""
        _, manifest = corpus
        hidden = [x for d in _docs(manifest, "S4") for p in d["pages"]
                  for x in p["planted"] if x.get("text_layer_only")]
        assert hidden
        for d in _docs(manifest, "S4"):
            for p in d["pages"]:
                image_texts = {x["text"] for x in p["planted"] if x["layer"] == "image"}
                for x in p["planted"]:
                    if x.get("text_layer_only"):
                        assert x["text"] not in image_texts


# ──────────────────────────────────────────────── metadata, annotations ──
class TestMetadata:
    def test_info_fields_read_back(self, corpus):
        out, manifest = corpus
        planted = [d for d in _docs(manifest, "S5") if d["metadata_planted"]]
        assert planted
        for d in planted:
            info = pypdf.PdfReader(str(out / d["file"])).metadata
            for item in d["metadata_planted"]:
                if item["field"].startswith("/"):
                    assert item["text"] in str(info.get(item["field"])), item

    def test_xmp_creator_reads_back(self, corpus):
        out, manifest = corpus
        for d in _docs(manifest, "S5"):
            xmp_items = [i for i in d["metadata_planted"] if i["field"] == "xmp:dc:creator"]
            if not xmp_items:
                continue
            raw = (out / d["file"]).read_bytes()
            assert b"x:xmpmeta" in raw
            assert xmp_items[0]["text"].encode() in raw

    def test_the_clean_variant_has_no_planted_values(self, corpus):
        out, manifest = corpus
        clean = [d for d in _docs(manifest, "S5") if not d["metadata_planted"]]
        assert clean
        names = {i["text"] for d in _docs(manifest, "S5") for i in d["metadata_planted"]}
        for d in clean:
            raw = (out / d["file"]).read_bytes()
            for n in names:
                assert n.encode() not in raw, n


class TestAnnotations:
    def _annots(self, path):
        reader = pypdf.PdfReader(str(path))
        found = []
        for page in reader.pages:
            for ref in page.get("/Annots") or []:
                found.append(ref.get_object())
        return reader, found

    def test_every_planted_annotation_reads_back(self, corpus):
        out, manifest = corpus
        for d in _docs(manifest, "S6"):
            _, annots = self._annots(out / d["file"])
            subtypes = {str(a.get("/Subtype")) for a in annots}
            assert {"/Text", "/FreeText", "/Highlight", "/Widget"} <= subtypes, subtypes
            blob = " ".join(str(a.get("/Contents", "")) + " " + str(a.get("/T", ""))
                            for a in annots)
            for item in d["annotations_planted"]:
                if item["where"] in ("contents", "author"):
                    assert item["text"] in blob, item

    def test_form_field_value_reads_back(self, corpus):
        out, manifest = corpus
        for d in _docs(manifest, "S6"):
            fields = pypdf.PdfReader(str(out / d["file"])).get_fields() or {}
            wanted = [i for i in d["annotations_planted"] if i["where"] == "field_value"]
            assert wanted
            for item in wanted:
                assert str(fields[item["field"]].get("/V")) == item["text"], item

    def test_attachment_name_reads_back(self, corpus):
        out, manifest = corpus
        for d in _docs(manifest, "S6"):
            names = set(pypdf.PdfReader(str(out / d["file"])).attachments)
            wanted = [i["text"] for i in d["annotations_planted"]
                      if i["where"] == "attachment_name"]
            assert wanted and set(wanted) <= names, names

    def test_annotations_sit_on_a_scanned_page(self, corpus):
        out, manifest = corpus
        for d in _docs(manifest, "S6"):
            doc = _open(out, d)
            assert doc[0].get_textpage().count_chars() == 0


# ─────────────────────────────────────────────────────────── containers ──
class TestContainers:
    def test_zip_tar_and_nested_zip_hold_a_pdf(self, corpus):
        out, manifest = corpus
        s8 = _docs(manifest, "S8")
        chains = [tuple(d["container"]) for d in s8 if d["container"]]
        assert any(len(c) == 2 for c in chains), chains     # zip in zip
        for d in s8:
            if not d["container"]:
                continue
            outer = out / d["file"]
            data = outer.read_bytes()
            for member in d["container"]:
                if zipfile.is_zipfile(io.BytesIO(data)):
                    data = zipfile.ZipFile(io.BytesIO(data)).read(member)
                else:
                    with tarfile.open(fileobj=io.BytesIO(data)) as tf:
                        data = tf.extractfile(member).read()
            assert data.startswith(b"%PDF-"), d["container"]

    def test_misnamed_files(self, corpus):
        out, manifest = corpus
        s8 = {d["file"]: d for d in _docs(manifest, "S8") if not d["container"]}
        bins = [f for f in s8 if f.endswith(".bin")]
        fakes = [f for f in s8 if f.endswith(".pdf") and not s8[f]["is_pdf"]]
        assert bins and fakes
        for f in bins:
            assert (out / f).read_bytes()[:1024].find(b"%PDF-") >= 0
        for f in fakes:
            assert b"%PDF-" not in (out / f).read_bytes()[:1024]


class TestBrokenAndLockedFiles:
    def test_user_password_file_is_locked(self, corpus):
        out, manifest = corpus
        locked = [d for d in _docs(manifest, "S9") if d["expected_error"] == "encrypted"]
        assert locked
        for d in locked:
            r = pypdf.PdfReader(str(out / d["file"]))
            assert r.is_encrypted
            assert r.decrypt("") == 0          # PasswordType.NOT_DECRYPTED

    def test_owner_password_only_file_opens(self, corpus):
        out, manifest = corpus
        owner = [d for d in _docs(manifest, "S9") if d.get("owner_password_only")]
        assert owner
        for d in owner:
            r = pypdf.PdfReader(str(out / d["file"]))
            assert r.is_encrypted and r.decrypt("") != 0
            assert d["expected_error"] is None

    def test_truncated_file_does_not_open(self, corpus):
        out, manifest = corpus
        broken = [d for d in _docs(manifest, "S9") if d["expected_error"] == "corrupt"]
        assert broken
        for d in broken:
            with pytest.raises(Exception):
                doc = pypdfium2.PdfDocument(str(out / d["file"]))
                for i in range(len(doc)):
                    doc[i].render(scale=0.2)


# ──────────────────────────────────────────────── determinism, fake names ──
class TestItIsReproducibleAndFake:
    def test_same_seed_same_bytes(self, tmp_path):
        a = pdf_synth.build_corpus(tmp_path / "a", seed=11, profile="small")
        b = pdf_synth.build_corpus(tmp_path / "b", seed=11, profile="small")
        assert a == b
        for d in a["documents"]:
            if d["set"] == "S9" and d["expected_error"] != "corrupt":
                continue                    # encryption salts are random by design
            assert ((tmp_path / "a" / d["file"]).read_bytes()
                    == (tmp_path / "b" / d["file"]).read_bytes()), d["file"]

    def test_a_different_seed_plants_different_people(self, tmp_path):
        a = pdf_synth.build_corpus(tmp_path / "a", seed=1, profile="small")
        b = pdf_synth.build_corpus(tmp_path / "b", seed=2, profile="small")

        def names(m):
            return {x["text"] for d in m["documents"] for p in d["pages"]
                    for x in p["planted"] if x["kind"] == "name"}
        assert names(a) != names(b)

    def test_every_planted_name_is_from_the_made_up_list(self, corpus):
        _, manifest = corpus
        for d in manifest["documents"]:
            for p in d["pages"]:
                for x in p["planted"]:
                    if x["kind"] != "name":
                        continue
                    first, last = x["text"].split(" ", 1)
                    assert first in pdf_synth.FIRST_NAMES, x
                    assert last in pdf_synth.LAST_NAMES, x
