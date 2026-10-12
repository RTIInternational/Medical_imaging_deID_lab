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
        assert sets == {"S1", "S2", "S3", "S4", "S5", "S6", "S7", "S8", "S9", "S10", "S11"}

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

    @pytest.mark.parametrize("set_name", ["S2", "S3", "S10"])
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
        assert checked >= (1 if set_name == "S10" else 3)   # S10 is one page

    def test_s2_mixes_all_four_rotations_and_the_no_text_pages(self, corpus):
        _, manifest = corpus
        pages = [p for d in _docs(manifest, "S2") for p in d["pages"]]
        assert {p["displayed_rotation"] for p in pages if p["kind"] == "form"} == {
            0, 90, 180, 270}
        assert {"blank", "photo"} <= {p["kind"] for p in pages}

    def test_s3_stores_sideways_pages_sideways(self, corpus):
        """The MediaBox is the stored image's shape, so nothing is cut off,
        and /Rotate turns it back to a portrait page.

        ⚠️ Until 2b-3 it was not: reportlab swaps the MediaBox for /Rotate 90
        and 270, so the 90 and 270 pages had a portrait MediaBox with the
        landscape image overflowing it by 180 pt, and displayed landscape.
        The correlation test above could not see it -- it compares 48 x 48
        thumbnails, which squash both shapes to a square.
        """
        out, manifest = corpus
        for d in _docs(manifest, "S3"):
            doc = _open(out, d)
            for p in d["pages"]:
                page = doc[p["page"] - 1]
                x0, y0, x1, y1 = page.get_mediabox(fallback_ok=False)
                stored = (792, 612) if p["stored_rotation"] in (90, 270) else (612, 792)
                assert (x1 - x0, y1 - y0) == stored, (p["page"], p["stored_rotation"])
                assert page.get_size() == (612, 792), p["page"]

    def test_s3_uses_the_rotate_flag_and_displays_upright(self, corpus):
        out, manifest = corpus
        for d in _docs(manifest, "S3"):
            doc = _open(out, d)
            for p in d["pages"]:
                assert p["rotate_flag"] in (90, 180, 270)
                assert doc[p["page"] - 1].get_rotation() == p["rotate_flag"]
                assert p["displayed_rotation"] == 0


class TestS10EveryFrameAtOnce:
    """S10 is PageGeometry's fixture: /Rotate 90, an offset CropBox, a MediaBox
    not at the origin, and content stored upside down. Its manifest claims are
    checked against what pdfium and pypdf read from the file."""

    def _s10(self, corpus):
        out, manifest = corpus
        [doc] = _docs(manifest, "S10")
        return out / doc["file"], doc["pages"][0]

    def test_rotation_flags_are_as_recorded(self, corpus):
        path, page = self._s10(corpus)
        assert (page["stored_rotation"], page["rotate_flag"], page["displayed_rotation"]) == (
            180, 90, 270)
        doc = pypdfium2.PdfDocument(str(path))
        assert doc[0].get_rotation() == 90

    def test_the_boxes_are_as_recorded(self, corpus):
        path, page = self._s10(corpus)
        p = pypdfium2.PdfDocument(str(path))[0]
        assert list(p.get_mediabox(fallback_ok=False)) == page["mediabox"] == [-12, -6, 690, 870]
        assert list(p.get_cropbox(fallback_ok=False)) == page["cropbox"] == [30, 21, 660, 843]
        assert list(p.get_bbox()) == page["cropbox"]
        r = pypdf.PdfReader(str(path)).pages[0]
        assert [float(v) for v in r.mediabox] == page["mediabox"]
        assert [float(v) for v in r.cropbox] == page["cropbox"]
        assert page["content_matrix"] == [-1, 0, 0, -1, 648, 828]

    @staticmethod
    def _glyph_boxes(page, text, near=None):
        """Per-character boxes of *text* on a pdfium page (nearest to *near*)."""
        tp = page.get_textpage()
        full = tp.get_text_range()
        candidates, at = [], full.find(text)
        while at >= 0:
            candidates.append([tp.get_charbox(i) for i in range(at, at + len(text))
                               if not full[i].isspace()])
            at = full.find(text, at + 1)
        assert candidates, text
        if near is None:
            return candidates
        return min(candidates, key=lambda boxes: abs(min(b[0] for b in boxes) - near[0])
                   + abs(min(b[1] for b in boxes) - near[1]))

    def test_every_glyph_is_the_upright_glyph_turned_by_the_content_matrix(self, corpus):
        """The formula, checked exactly: each S10 character box equals the
        same character's box on the upright vector page, mapped through
        (x, y) -> (648 - x, 828 - y)."""
        path, page = self._s10(corpus)
        s10 = pypdfium2.PdfDocument(str(path))[0]
        spec = pdf_synth.form_page_spec(page["form_seed"], page["page_seed"])
        upright = pypdfium2.PdfDocument(pdf_synth.vector_form_pdf(spec)[0])[0]
        layer = [x for x in page["planted"] if x["layer"] == "text_layer"]
        assert len(layer) >= 10
        for item in layer:
            x0, top, x1, bottom = item["bbox_pt"]
            mine = self._glyph_boxes(upright, item["text"], near=(x0, 792 - bottom))
            ux0, uy0, _ux1, _uy1 = item["bbox_user_pt"]
            theirs = self._glyph_boxes(s10, item["text"], near=(ux0, uy0))
            assert len(mine) == len(theirs)
            for (l, b, r, t), got in zip(mine, theirs):
                want = (648 - r, 828 - t, 648 - l, 828 - b)
                assert max(abs(g - w) for g, w in zip(got, want)) < 0.01, (item, got, want)

    def test_recorded_user_space_boxes_hold_the_glyphs(self, corpus):
        """``bbox_user_pt`` spans the advance widths and the font's ascent and
        descent, so the inked glyphs sit inside it (side bearings, up to ~2 pt
        for a final '1' at 11 pt, keep them from touching its ends)."""
        path, page = self._s10(corpus)
        s10 = pypdfium2.PdfDocument(str(path))[0]
        for item in (x for x in page["planted"] if x["layer"] == "text_layer"):
            x_min, y_min, x_max, y_max = item["bbox_user_pt"]
            boxes = self._glyph_boxes(s10, item["text"], near=(x_min, y_min))
            left, bottom = min(b[0] for b in boxes), min(b[1] for b in boxes)
            right, top = max(b[2] for b in boxes), max(b[3] for b in boxes)
            slack = 0.5
            assert x_min - slack <= left < right <= x_max + slack, (item, left, right)
            assert y_min - slack <= bottom < top <= y_max + slack, (item, bottom, top)
            assert (right - left) >= 0.75 * (x_max - x_min), item

    def test_the_content_really_is_upside_down(self, corpus):
        """Reading order runs right to left in user space."""
        path, page = self._s10(corpus)
        p = pypdfium2.PdfDocument(str(path))[0]
        tp = p.get_textpage()
        full = tp.get_text_range()
        name = next(x for x in page["planted"] if x["layer"] == "text_layer"
                    and x["kind"] == "name")["text"]
        at = full.find(name)
        first, last = tp.get_charbox(at), tp.get_charbox(at + len(name) - 1)
        assert first[0] > last[0]

    def test_every_planted_item_has_a_user_space_box(self, corpus):
        _path, page = self._s10(corpus)
        for item in page["planted"]:
            x0, top, x1, bottom = item["bbox_pt"]
            assert item["bbox_user_pt"] == [round(648 - x1, 2), round(36 + top, 2),
                                            round(648 - x0, 2), round(36 + bottom, 2)]
            # Inside the visible (crop) box.
            cx0, cy0, cx1, cy1 = page["cropbox"]
            ux0, uy0, ux1, uy1 = item["bbox_user_pt"]
            assert cx0 <= ux0 < ux1 <= cx1 and cy0 <= uy0 < uy1 <= cy1, item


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
