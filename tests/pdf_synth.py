"""Synthetic PDFs with exactly known contents, for the PDF review pipeline.

PDF review pipeline, Phase 0. Public sample PDFs are realistic but come with no
answer key: nobody has recorded which strings on a 1952 typewritten report are
PII, or where they sit. This module writes PDFs whose every planted value is
recorded in a ``manifest.json`` -- what it says, what kind of PII it is, which
page, which layer (page image, text layer, metadata, annotation) and, for page
content, its box in points. Measurements and tests score against that.

Nothing here is real. Names are combinations from two fixed lists of common
first and last names; phone numbers sit in the 555-01xx block reserved for
fiction; IDs are random digits.

How a scanned page is made
--------------------------
1. ``reportlab`` draws a vector clinical form; each planted string's box is
   computed from the font's metrics, not measured afterwards.
2. ``pypdfium2`` rasterises it at the profile's scan DPI.
3. It is made to look scanned -- grey, noise, slight blur, slight skew, JPEG.
4. It is rotated (``stored_rotation``) and placed back into a PDF as one image.

Rotation, recorded three ways per page
--------------------------------------
``stored_rotation``
    Clockwise degrees the content is rotated inside the stored image.
``rotate_flag``
    The page's ``/Rotate`` entry. A viewer turns the page clockwise by it.
``displayed_rotation``
    Clockwise degrees the content is rotated as a viewer shows it, i.e. after
    ``/Rotate``: ``(stored_rotation + rotate_flag) % 360``. **This is what
    orientation detection must find and undo.** S3 stores content turned one
    way and sets ``/Rotate`` to turn it back, as many scanners do, so it
    displays upright.

Boxes are always in the *upright* page frame, points, origin top-left:
``[x0, top, x1, bottom]``. S10, whose content is stored upside down inside a
larger, cropped page, also records ``bbox_user_pt``: the same box in PDF user
space (points, y up, unrotated), ``[x_min, y_min, x_max, y_max]``.

Determinism: the same seed and profile give byte-identical files, except the
two encrypted S9 files, whose AES salts are random by design.
"""
from __future__ import annotations

import gzip
import io
import json
import random
import tarfile
import zipfile
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image, ImageFilter

PAGE_W, PAGE_H = 612.0, 792.0          # US letter, points

#: Made-up people. Two short lists of common names; a planted name is one of
#: each. Not drawn from any record.
FIRST_NAMES = (
    "Maria", "James", "Linda", "Robert", "Patricia", "Michael", "Jennifer",
    "William", "Elizabeth", "David", "Susan", "Richard", "Karen", "Thomas",
)
LAST_NAMES = (
    "Gonzalez", "Whitfield", "Okafor", "Lindqvist", "Petrakis", "Halvorsen",
    "Abernathy", "Castellano", "Nakamura", "Brennan", "Delacroix", "Ivanova",
    "Fairbanks", "Moreau",
)
STREETS = ("Willow Creek Rd", "Oak Hollow Dr", "Pine Ridge Ln", "Cedar Bluff Ct",
           "Maple Shade Ave", "Juniper Run Way")

PROFILES = {
    # Unit tests: tiny scans, few pages. Fast, not for OCR.
    "small": {"scan_dpi": 50, "s2_pattern": [0, 90, "blank", 180, 270, "photo"],
              "skew_max": 0.0},
    # Measurement: scanner-like resolution, a longer mixed document.
    "full": {"scan_dpi": 300,
             "s2_pattern": [0, 90, 180, 270, 0, "blank", 270, 180, "photo", 90, 0, 180],
             "skew_max": 1.0},
}

FONT = "Helvetica"


# ───────────────────────────────────────────────────────────── the people ──
def _rng(*parts) -> random.Random:
    # A str seed is hashed with SHA-512 by random.seed, so this is stable
    # across processes regardless of PYTHONHASHSEED.
    return random.Random("|".join(str(p) for p in parts))


def _person(rng: random.Random) -> str:
    return f"{rng.choice(FIRST_NAMES)} {rng.choice(LAST_NAMES)}"


def form_page_spec(seed: int, page: int, kind: str = "form") -> Dict:
    """The fake values for one page. Pure: the same arguments, the same page."""
    rng = _rng("form", seed, page)
    seven = f"{rng.randrange(10**6, 10**7)}"
    return {
        "seed": seed, "page": page, "kind": kind,
        "name": _person(rng),
        "companion": _person(rng),
        "contact": _person(rng),
        "dob": f"{rng.randint(1, 12):02d}/{rng.randint(1, 28):02d}/{rng.randint(1931, 1999)}",
        "mrn": f"{rng.randrange(10**7, 10**8)}",
        "study_id": f"M-{seven}",
        "alt_id": f"M{seven}",
        "phone": f"(919) 555-01{rng.randint(0, 99):02d}",
        "contact_phone": f"(984) 555-01{rng.randint(0, 99):02d}",
        "address": f"{rng.randint(100, 9899)} {rng.choice(STREETS)}, Durham, NC 277{rng.randint(0, 99):02d}",
        "ssn": f"123-45-{rng.randint(6700, 6799)}",
        "room": f"{rng.randint(20000, 29999)}",
    }


# ─────────────────────────────────────────────────────── the vector page ──
def _canvas(buf, pagesize=(PAGE_W, PAGE_H)):
    from reportlab.pdfgen import canvas

    # invariant=1: fixed creation date and document ID, so output is stable.
    return canvas.Canvas(buf, pagesize=pagesize, invariant=1)


def _box(x: float, baseline: float, text: str, size: float) -> List[float]:
    from reportlab.pdfbase.pdfmetrics import getAscentDescent, stringWidth

    ascent, descent = getAscentDescent(FONT, size)
    width = stringWidth(text, FONT, size)
    return [round(x, 2), round(PAGE_H - (baseline + ascent), 2),
            round(x + width, 2), round(PAGE_H - (baseline + descent), 2)]


def _draw_planted(c, x, baseline, label, value, kind, size, planted, layer="image",
                  invisible=False, **extra):
    """Draw ``label + value``; record the value's box. Returns the line."""
    from reportlab.pdfbase.pdfmetrics import stringWidth

    line = f"{label}{value}"
    if invisible:
        t = c.beginText(x, baseline)
        t.setFont(FONT, size)
        t.setTextRenderMode(3)                   # invisible: an OCR text layer
        t.textOut(line)
        c.drawText(t)
    else:
        c.setFont(FONT, size)
        c.drawString(x, baseline, line)
    if kind is not None:
        vx = x + stringWidth(label, FONT, size)
        planted.append({"text": value, "kind": kind, "bbox_pt": _box(vx, baseline, value, size),
                        "font_pt": size, "layer": layer, **extra})
    return line


def _form_content(c, spec: Dict, planted: List[Dict], layer="image", invisible=False):
    """The clinical-form layout. Draws onto ``c`` and records into ``planted``."""
    d = dict(layer=layer, invisible=invisible)
    if not invisible:
        c.setFont(FONT, 16)
        c.drawString(72, 740, "Outpatient Echocardiography Report")
    y = 700
    fields = [
        ("Patient Name: ", spec["name"], "name"),
        ("DOB: ", spec["dob"], "dob"),
        ("MRN: ", spec["mrn"], "mrn"),
        ("Study ID: ", spec["study_id"], "study_id"),
        ("Alternate ID: ", spec["alt_id"], "study_id"),
        ("Phone: ", spec["phone"], "phone"),
        ("Address: ", spec["address"], "address"),
        ("SSN: ", spec["ssn"], "ssn"),
    ]
    for label, value, kind in fields:
        _draw_planted(c, 72, y, label, value, kind, 11, planted, **d)
        y -= 22
    # Decoys: look like what the patterns catch, are not PII.
    y -= 8
    for label, value in (("LVEF ", "55%"), ("Protocol ", "Visit_2"),
                         ("Room ", spec["room"]), ("Reference range ", "3.5-5.0")):
        _draw_planted(c, 72, y, label, value, "decoy", 11, planted, **d)
        y -= 22
    # A name inside running text.
    y -= 8
    _draw_planted(c, 72, y, "Seen today; accompanied by ", spec["companion"], "name", 10,
                  planted, **d)
    # Small print.
    _draw_planted(c, 72, 60, "Confidential: contains PHI for ", spec["name"], "name", 6.5,
                  planted, **d)
    _draw_planted(c, 72, 50, "Record reference MRN ", spec["mrn"], "mrn", 6.5, planted, **d)


def _sweep_content(c, spec: Dict, planted: List[Dict]):
    """S7: one identity at 6, 7, 8, 10 and 12 pt, for the resolution measurement."""
    c.setFont(FONT, 14)
    c.drawString(72, 740, "Small print sweep")
    y = 700
    for size in (6, 7, 8, 10, 12):
        _draw_planted(c, 72, y, f"{size}pt name: ", spec["name"], "name", size, planted)
        _draw_planted(c, 300, y, "DOB ", spec["dob"], "dob", size, planted)
        _draw_planted(c, 420, y, "MRN ", spec["mrn"], "mrn", size, planted)
        y -= max(30, size * 3)


def vector_form_pdf(spec: Dict) -> Tuple[bytes, List[Dict]]:
    """A one-page vector PDF of the page described by ``spec``, and its plants."""
    buf = io.BytesIO()
    c = _canvas(buf)
    planted: List[Dict] = []
    if spec["kind"] == "sweep":
        _sweep_content(c, spec, planted)
    else:
        _form_content(c, spec, planted)
    c.showPage()
    c.save()
    return buf.getvalue(), planted


def _render(pdf_bytes: bytes, dpi: float) -> np.ndarray:
    import pypdfium2

    doc = pypdfium2.PdfDocument(pdf_bytes)
    try:
        return doc[0].render(scale=dpi / 72.0).to_numpy()
    finally:
        doc.close()


def upright_reference(page: Dict, profile: str = "small") -> np.ndarray:
    """The page's upright content rendered at 72 DPI -- the answer key for
    rotation checks."""
    spec = form_page_spec(page["form_seed"], page["page_seed"], page["kind"])
    pdf_bytes, _ = vector_form_pdf(spec)
    return _render(pdf_bytes, 72)


# ─────────────────────────────────────────────────────────── the "scan" ──
def _scanned(gray: np.ndarray, rng: np.random.Generator, skew: float) -> Image.Image:
    noisy = gray.astype(np.float32) + rng.normal(0, 7, gray.shape)
    im = Image.fromarray(np.clip(noisy, 0, 255).astype(np.uint8), "L")
    im = im.filter(ImageFilter.GaussianBlur(0.6))
    if skew:
        im = im.rotate(skew, resample=Image.BICUBIC, fillcolor=245)
    return im


def _scan_image(kind: str, spec: Dict, dpi: int, seed_parts, skew: float) -> Image.Image:
    nrng = np.random.default_rng(abs(hash_seed(seed_parts)))
    w, h = int(PAGE_W * dpi / 72), int(PAGE_H * dpi / 72)
    if kind == "blank":
        return _scanned(np.full((h, w), 246, np.uint8), nrng, 0)
    if kind == "photo":
        coarse = nrng.uniform(30, 220, (12, 10)).astype(np.uint8)
        smooth = np.asarray(Image.fromarray(coarse, "L").resize((w, h), Image.BICUBIC))
        return _scanned(smooth, nrng, 0)
    pdf_bytes, _ = vector_form_pdf(spec)
    rgb = _render(pdf_bytes, dpi)
    gray = np.asarray(Image.fromarray(rgb).convert("L"))
    return _scanned(gray, nrng, skew)


def hash_seed(parts) -> int:
    import hashlib

    return int.from_bytes(hashlib.sha256(repr(parts).encode()).digest()[:8], "big")


def _jpeg(im: Image.Image) -> bytes:
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=70, optimize=False)
    return buf.getvalue()


def _image_page(c, im: Image.Image, stored_rotation: int, rotate_flag: int = 0):
    """Place ``im`` (upright content) rotated clockwise by ``stored_rotation``
    as a full-page image, then set ``/Rotate``."""
    from reportlab.lib.utils import ImageReader

    arr = np.rot90(np.asarray(im), k=-(stored_rotation // 90))
    rotated = Image.fromarray(np.ascontiguousarray(arr), "L")
    size = (PAGE_H, PAGE_W) if stored_rotation in (90, 270) else (PAGE_W, PAGE_H)
    # ⚠️ reportlab takes the page size as the *displayed* size: with /Rotate 90
    # or 270 it writes the MediaBox swapped (pdfdoc.PDFPage). Until 2b-3 this
    # passed the stored size, so S3's sideways pages got a portrait MediaBox
    # with the landscape image overflowing it -- 180 pt of content cut off,
    # and the page displayed landscape. And the rotation persists to later
    # pages, so it is set on every page, 0 included.
    c.setPageRotation(rotate_flag)
    c.setPageSize(size[::-1] if rotate_flag in (90, 270) else size)
    c.drawImage(ImageReader(io.BytesIO(_jpeg(rotated))), 0, 0, size[0], size[1])


# ───────────────────────────────────────────────────────── the documents ──
def _page_entry(n, kind, spec_seed, page_seed, planted, *, stored=0, flag=0, skew=0.0, dpi=0):
    return {"page": n, "kind": kind, "form_seed": spec_seed, "page_seed": page_seed,
            "stored_rotation": stored, "rotate_flag": flag,
            "displayed_rotation": (stored + flag) % 360, "skew_deg": round(skew, 3),
            "scan_dpi": dpi, "bbox_frame": "upright", "planted": planted}


def _doc_entry(file, set_name, pages, **kw):
    entry = {"file": file, "set": set_name, "container": None, "is_pdf": True,
             "expected_error": None, "metadata_planted": [], "annotations_planted": [],
             "pages": pages}
    entry.update(kw)
    return entry


def _scanned_doc(seed: int, prof: Dict, pages_plan, set_name: str, *, flags=None,
                 doc_seed=None) -> Tuple[bytes, List[Dict]]:
    """A multi-page image-only PDF. ``pages_plan`` items are a stored rotation
    (int) or ``"blank"``/``"photo"``/``"sweep"``."""
    flags = flags or [0] * len(pages_plan)
    doc_seed = doc_seed if doc_seed is not None else set_name
    buf = io.BytesIO()
    c = _canvas(buf)
    entries = []
    srng = _rng("skew", seed, doc_seed)
    for i, (item, flag) in enumerate(zip(pages_plan, flags), start=1):
        page_seed = f"{doc_seed}-{i}"
        if item in ("blank", "photo"):
            kind, stored, planted, spec = item, 0, [], {"kind": item}
        else:
            kind = "sweep" if item == "sweep" else "form"
            stored = 0 if item == "sweep" else int(item)
            spec = form_page_spec(seed, page_seed, kind)
            _, planted = vector_form_pdf(spec)
        skew = srng.uniform(-prof["skew_max"], prof["skew_max"]) if kind in ("form", "sweep") else 0.0
        im = _scan_image(kind, spec, prof["scan_dpi"], (seed, doc_seed, i), skew)
        _image_page(c, im, stored, flag)
        c.showPage()
        entries.append(_page_entry(i, kind, seed, page_seed, planted, stored=stored,
                                   flag=flag, skew=skew, dpi=prof["scan_dpi"]))
    c.save()
    return buf.getvalue(), entries


def _text_layer_doc(seed: int, prof: Dict, hidden: bool) -> Tuple[bytes, List[Dict]]:
    """S4: an upright scanned page with an invisible OCR text layer on top."""
    doc_seed = "S4-hidden" if hidden else "S4"
    page_seed = f"{doc_seed}-1"
    spec = form_page_spec(seed, page_seed)
    _, image_planted = vector_form_pdf(spec)
    im = _scan_image("form", spec, prof["scan_dpi"], (seed, doc_seed, 1), 0.0)
    buf = io.BytesIO()
    c = _canvas(buf)
    _image_page(c, im, 0)
    layer: List[Dict] = []
    _form_content(c, spec, layer, layer="text_layer", invisible=True)
    if hidden:
        # Present in the text layer only -- nothing in the image says it.
        _draw_planted(c, 330, 700, "Emergency contact: ", spec["contact"], "name", 9, layer,
                      layer="text_layer", invisible=True, text_layer_only=True)
        _draw_planted(c, 330, 686, "Contact phone: ", spec["contact_phone"], "phone", 9, layer,
                      layer="text_layer", invisible=True, text_layer_only=True)
    c.showPage()
    c.save()
    entry = _page_entry(1, "form", seed, page_seed, image_planted + layer, dpi=prof["scan_dpi"])
    return buf.getvalue(), [entry]


def _xmp_packet(creator: str, title: str) -> bytes:
    return (
        '<?xpacket begin="﻿" id="W5M0MpCehiHzreSzNTczkc9d"?>'
        '<x:xmpmeta xmlns:x="adobe:ns:meta/">'
        '<rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">'
        '<rdf:Description rdf:about="" xmlns:dc="http://purl.org/dc/elements/1.1/">'
        f'<dc:creator><rdf:Seq><rdf:li>{creator}</rdf:li></rdf:Seq></dc:creator>'
        f'<dc:title><rdf:Alt><rdf:li xml:lang="x-default">{title}</rdf:li></rdf:Alt></dc:title>'
        '</rdf:Description></rdf:RDF></x:xmpmeta><?xpacket end="w"?>'
    ).encode("utf-8")


def _pypdf_bytes(writer) -> bytes:
    out = io.BytesIO()
    writer.write(out)
    return out.getvalue()


def _with_metadata(pdf_bytes: bytes, info: Dict[str, str], xmp: bytes = None) -> bytes:
    from pypdf import PdfReader, PdfWriter
    from pypdf.generic import NameObject, StreamObject

    writer = PdfWriter(clone_from=PdfReader(io.BytesIO(pdf_bytes)))
    writer.add_metadata(info)
    if xmp is not None:
        stream = StreamObject()
        stream.set_data(xmp)
        stream.update({NameObject("/Type"): NameObject("/Metadata"),
                       NameObject("/Subtype"): NameObject("/XML")})
        writer._root_object[NameObject("/Metadata")] = writer._add_object(stream)
    return _pypdf_bytes(writer)


def _annotated_doc(seed: int, prof: Dict) -> Tuple[bytes, List[Dict], List[Dict]]:
    """S6: a scanned page carrying annotations, form fields and an attachment."""
    from pypdf import PdfReader, PdfWriter
    from pypdf.annotations import FreeText, Highlight, Text
    from pypdf.generic import ArrayObject, FloatObject, NameObject, TextStringObject

    page_seed = "S6-1"
    spec = form_page_spec(seed, page_seed)
    _, image_planted = vector_form_pdf(spec)
    im = _scan_image("form", spec, prof["scan_dpi"], (seed, "S6", 1), 0.0)
    buf = io.BytesIO()
    c = _canvas(buf)
    _image_page(c, im, 0)
    c.acroForm.textfield(name="patient_name", value=spec["name"], x=330, y=600,
                         width=200, height=18, borderWidth=1, forceBorder=True)
    c.acroForm.checkbox(name="consent_signed", x=330, y=570, size=14, checked=True)
    c.showPage()
    c.save()

    writer = PdfWriter(clone_from=PdfReader(io.BytesIO(buf.getvalue())))
    note = Text(rect=(400, 700, 420, 720), text=f"Call back {spec['contact']} at {spec['contact_phone']}")
    note[NameObject("/T")] = TextStringObject(spec["companion"])
    writer.add_annotation(0, note)
    free = FreeText(text=f"Verify DOB {spec['dob']}", rect=(330, 520, 560, 545))
    writer.add_annotation(0, free)
    x0, y0, x1, y1 = 72, PAGE_H - 712, 300, PAGE_H - 698
    quad = ArrayObject([FloatObject(v) for v in (x0, y1, x1, y1, x0, y0, x1, y0)])
    hl = Highlight(rect=(x0, y0, x1, y1), quad_points=quad)
    hl[NameObject("/Contents")] = TextStringObject(f"MRN {spec['mrn']} confirmed")
    writer.add_annotation(0, hl)
    last = spec["name"].split(" ", 1)[1]
    attachment = f"{last}_labs.txt"
    writer.add_attachment(attachment, b"Synthetic attachment. No real data.\n")

    first, _, last_c = spec["contact"].partition(" ")
    annots = [
        {"where": "contents", "subtype": "/Text", "text": spec["contact"], "kind": "name"},
        {"where": "contents", "subtype": "/Text", "text": spec["contact_phone"], "kind": "phone"},
        {"where": "author", "subtype": "/Text", "text": spec["companion"], "kind": "name"},
        {"where": "contents", "subtype": "/FreeText", "text": spec["dob"], "kind": "dob"},
        {"where": "contents", "subtype": "/Highlight", "text": spec["mrn"], "kind": "mrn"},
        {"where": "field_value", "field": "patient_name", "text": spec["name"], "kind": "name"},
        {"where": "attachment_name", "text": attachment, "kind": "name"},
    ]
    entry = _page_entry(1, "form", seed, page_seed, image_planted, dpi=prof["scan_dpi"])
    return _pypdf_bytes(writer), [entry], annots


def _zip_bytes(members: List[Tuple[str, bytes]]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for name, data in members:
            info = zipfile.ZipInfo(name, date_time=(2020, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            zf.writestr(info, data)
    return buf.getvalue()


def _targz_bytes(members: List[Tuple[str, bytes]]) -> bytes:
    raw = io.BytesIO()
    with tarfile.open(fileobj=raw, mode="w", format=tarfile.USTAR_FORMAT) as tf:
        for name, data in members:
            ti = tarfile.TarInfo(name)
            ti.size, ti.mtime, ti.mode = len(data), 0, 0o644
            tf.addfile(ti, io.BytesIO(data))
    out = io.BytesIO()
    with gzip.GzipFile(fileobj=out, mode="wb", mtime=0) as gz:
        gz.write(raw.getvalue())
    return out.getvalue()


#: S10's page: bigger than the content, so the content can sit off-centre.
S10_PAGE = (684.0, 864.0)
#: Where the upright content lands: rotated 180 degrees about the origin, then
#: moved by (648, 828) -- a content point (x, y) is user point (648 - x, 828 - y).
S10_CONTENT_MATRIX = [-1.0, 0.0, 0.0, -1.0, 648.0, 828.0]
S10_CROPBOX = [30.0, 21.0, 660.0, 843.0]
#: Set afterwards with pypdf: reportlab writes a MediaBox at the origin, and
#: the point is one that is not.
S10_MEDIABOX = [-12.0, -6.0, 690.0, 870.0]


def _rotated_cropped_doc(seed: int, prof: Dict) -> Tuple[bytes, List[Dict]]:
    """S10: every frame at once -- the coordinate fixture for PageGeometry.

    An S4-style page (scan image plus an invisible text layer at the same
    positions) stored **upside down** inside a larger page, with an offset
    CropBox, a MediaBox that does not start at the origin, and ``/Rotate 90``.
    A box that comes out right here has had every term of the mapping right:
    the visible box's origin, the y flip, the page rotation and the content
    rotation.

    Each planted item also gets ``bbox_user_pt``: its box in PDF user space
    (points, y up, unrotated -- the frame pdfium's character boxes use),
    ``[x_min, y_min, x_max, y_max]``. From the upright box ``[x0, top, x1,
    bottom]`` that is ``[648 - x1, 36 + top, 648 - x0, 36 + bottom]``: the
    180-degree turn mirrors x about 648, and a content height ``792 - top``
    lands at ``828 - (792 - top)``.
    """
    from pypdf import PdfReader, PdfWriter
    from pypdf.generic import RectangleObject
    from reportlab.lib.utils import ImageReader

    doc_seed, page_seed = "S10", "S10-1"
    spec = form_page_spec(seed, page_seed)
    _, image_planted = vector_form_pdf(spec)
    im = _scan_image("form", spec, prof["scan_dpi"], (seed, doc_seed, 1), 0.0)
    buf = io.BytesIO()
    c = _canvas(buf, pagesize=S10_PAGE)
    c.saveState()
    c.translate(S10_CONTENT_MATRIX[4], S10_CONTENT_MATRIX[5])
    c.rotate(180)
    c.drawImage(ImageReader(io.BytesIO(_jpeg(im))), 0, 0, PAGE_W, PAGE_H)
    layer: List[Dict] = []
    _form_content(c, spec, layer, layer="text_layer", invisible=True)
    c.restoreState()
    c.setCropBox(tuple(S10_CROPBOX))
    c.setPageRotation(90)
    c.showPage()
    c.save()

    writer = PdfWriter(clone_from=PdfReader(io.BytesIO(buf.getvalue())))
    writer.pages[0].mediabox = RectangleObject(S10_MEDIABOX)
    planted = [dict(item) for item in image_planted + layer]
    for item in planted:
        x0, top, x1, bottom = item["bbox_pt"]
        item["bbox_user_pt"] = [round(648 - x1, 2), round(36 + top, 2),
                                round(648 - x0, 2), round(36 + bottom, 2)]
    entry = _page_entry(1, "form", seed, page_seed, planted, stored=180, flag=90,
                        dpi=prof["scan_dpi"])
    entry.update(page_size_pt=list(S10_PAGE), mediabox=list(S10_MEDIABOX),
                 cropbox=list(S10_CROPBOX), content_matrix=list(S10_CONTENT_MATRIX))
    return _pypdf_bytes(writer), [entry]


def _hidden_layer_doc(seed: int) -> Tuple[bytes, List[Dict]]:
    """S11: a vector page with one line of text in an optional-content layer
    that is OFF by default (``/OCProperties /D /OFF``), beside ordinary text.

    Phase 4a-5 asked whether pdfium's text page reads text in a hidden layer
    -- a viewer does not show it, but it is in the file. The manifest records
    both lines; ``layer`` is ``"text_layer"`` for the visible one and
    ``"hidden_layer"`` for the other.
    """
    from pypdf import PdfReader, PdfWriter
    from pypdf.generic import (ArrayObject, DictionaryObject, NameObject, StreamObject,
                               TextStringObject)

    page_seed = "S11-1"
    spec = form_page_spec(seed, page_seed)
    buf = io.BytesIO()
    c = _canvas(buf)
    planted: List[Dict] = []
    _draw_planted(c, 72, 700, "Patient Name: ", spec["name"], "name", 11, planted,
                  layer="text_layer")
    c.showPage()
    c.save()

    writer = PdfWriter(clone_from=PdfReader(io.BytesIO(buf.getvalue())))
    page = writer.pages[0]
    ocg = writer._add_object(DictionaryObject({
        NameObject("/Type"): NameObject("/OCG"),
        NameObject("/Name"): TextStringObject("Reviewer notes"),
    }))
    resources = page["/Resources"].get_object()
    font = next(iter(resources["/Font"].get_object()))           # reportlab's Helvetica
    resources[NameObject("/Properties")] = DictionaryObject({NameObject("/oc1"): ocg})
    hidden_label, hidden_value = "Emergency contact: ", spec["contact"]
    content = (f"/OC /oc1 BDC BT {font} 11 Tf 72 640 Td ({hidden_label}{hidden_value}) Tj ET EMC"
               ).encode("latin-1")
    stream = StreamObject()
    stream.set_data(content)
    existing = page.raw_get("/Contents")           # a reference: streams must stay indirect
    parts = existing.get_object() if isinstance(existing.get_object(), list) else [existing]
    page[NameObject("/Contents")] = ArrayObject(list(parts) + [writer._add_object(stream)])
    writer._root_object[NameObject("/OCProperties")] = DictionaryObject({
        NameObject("/OCGs"): ArrayObject([ocg]),
        NameObject("/D"): DictionaryObject({
            NameObject("/Order"): ArrayObject([ocg]),
            NameObject("/OFF"): ArrayObject([ocg]),
        }),
    })
    from reportlab.pdfbase.pdfmetrics import stringWidth

    vx = 72 + stringWidth(hidden_label, FONT, 11)
    planted.append({"text": hidden_value, "kind": "name", "bbox_pt": _box(vx, 640, hidden_value, 11),
                    "font_pt": 11, "layer": "hidden_layer"})
    entry = _page_entry(1, "vector", seed, page_seed, planted)
    return _pypdf_bytes(writer), [entry]


def _encrypted(pdf_bytes: bytes, user: str, owner: str) -> bytes:
    from pypdf import PdfReader, PdfWriter

    writer = PdfWriter(clone_from=PdfReader(io.BytesIO(pdf_bytes)))
    writer.encrypt(user_password=user, owner_password=owner, algorithm="AES-128")
    return _pypdf_bytes(writer)


# ──────────────────────────────────────────────────────────────── corpus ──
def build_corpus(out_dir, *, seed: int = 0, profile: str = "small") -> Dict:
    """Write every set S1-S11 into ``out_dir`` plus ``manifest.json``; return it."""
    prof = PROFILES[profile]
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    docs: List[Dict] = []

    def write(name: str, data: bytes):
        (out / name).write_bytes(data)

    # S1 -- one upright scanned page.
    s1, s1_pages = _scanned_doc(seed, prof, [0], "S1")
    write("s1_baseline.pdf", s1)
    docs.append(_doc_entry("s1_baseline.pdf", "S1", s1_pages))

    # S2 -- mixed content rotations, a blank page and a photo page.
    s2, s2_pages = _scanned_doc(seed, prof, prof["s2_pattern"], "S2")
    write("s2_mixed_rotation.pdf", s2)
    docs.append(_doc_entry("s2_mixed_rotation.pdf", "S2", s2_pages))

    # S3 -- stored turned, /Rotate turns it back: displays upright.
    flags = [90, 180, 270]
    s3, s3_pages = _scanned_doc(seed, prof, [(360 - f) % 360 for f in flags], "S3", flags=flags)
    write("s3_rotate_flag.pdf", s3)
    docs.append(_doc_entry("s3_rotate_flag.pdf", "S3", s3_pages))

    # S4 -- text layer, faithful and with text-layer-only PII.
    for hidden, name in ((False, "s4_text_layer.pdf"), (True, "s4_hidden_text.pdf")):
        data, pages = _text_layer_doc(seed, prof, hidden)
        write(name, data)
        docs.append(_doc_entry(name, "S4", pages))

    # S5 -- metadata with PII, and a clean twin.
    base, base_pages = _scanned_doc(seed, prof, [0], "S5", doc_seed="S5")
    meta_spec = form_page_spec(seed, "S5-meta")
    info = {"/Author": meta_spec["name"],
            "/Title": f"Discharge summary MRN {meta_spec['mrn']}",
            "/Subject": f"Follow-up for {meta_spec['companion']}",
            "/Keywords": f"echo; {meta_spec['study_id']}; DOB {meta_spec['dob']}"}
    write("s5_metadata.pdf", _with_metadata(base, info, _xmp_packet(meta_spec["contact"], "Echo report")))
    docs.append(_doc_entry("s5_metadata.pdf", "S5", base_pages, metadata_planted=[
        {"field": "/Author", "text": meta_spec["name"], "kind": "name"},
        {"field": "/Title", "text": meta_spec["mrn"], "kind": "mrn"},
        {"field": "/Subject", "text": meta_spec["companion"], "kind": "name"},
        {"field": "/Keywords", "text": meta_spec["study_id"], "kind": "study_id"},
        {"field": "/Keywords", "text": meta_spec["dob"], "kind": "dob"},
        {"field": "xmp:dc:creator", "text": meta_spec["contact"], "kind": "name"},
    ]))
    write("s5_metadata_clean.pdf", _with_metadata(base, {"/Title": "Echo report", "/Author": "Imaging dept"},
                                                  _xmp_packet("Imaging dept", "Echo report")))
    docs.append(_doc_entry("s5_metadata_clean.pdf", "S5", base_pages))

    # S6 -- annotations, form fields and an attachment on a scanned page.
    s6, s6_pages, s6_annots = _annotated_doc(seed, prof)
    write("s6_annotations.pdf", s6)
    docs.append(_doc_entry("s6_annotations.pdf", "S6", s6_pages, annotations_planted=s6_annots))

    # S7 -- the small-print sweep.
    s7, s7_pages = _scanned_doc(seed, prof, ["sweep"], "S7")
    write("s7_small_print.pdf", s7)
    docs.append(_doc_entry("s7_small_print.pdf", "S7", s7_pages))

    # S8 -- containers and misnamed files (all carry S1).
    write("s8_in.zip", _zip_bytes([("docs/scan.pdf", s1)]))
    docs.append(_doc_entry("s8_in.zip", "S8", s1_pages, container=["docs/scan.pdf"]))
    write("s8_nested.zip", _zip_bytes([("inner.zip", _zip_bytes([("deep/scan.pdf", s1)]))]))
    docs.append(_doc_entry("s8_nested.zip", "S8", s1_pages, container=["inner.zip", "deep/scan.pdf"]))
    write("s8_in.tar.gz", _targz_bytes([("scans/scan.pdf", s1)]))
    docs.append(_doc_entry("s8_in.tar.gz", "S8", s1_pages, container=["scans/scan.pdf"]))
    write("s8_misnamed.bin", s1)
    docs.append(_doc_entry("s8_misnamed.bin", "S8", s1_pages))
    write("s8_not_really.pdf", b"This is a plain text file with a .pdf name.\n")
    docs.append(_doc_entry("s8_not_really.pdf", "S8", [], is_pdf=False, expected_error="not_pdf"))

    # S9 -- locked and broken.
    write("s9_user_password.pdf", _encrypted(s1, user="locked", owner="owner"))
    docs.append(_doc_entry("s9_user_password.pdf", "S9", s1_pages, expected_error="encrypted"))
    write("s9_owner_only.pdf", _encrypted(s1, user="", owner="owner"))
    docs.append(_doc_entry("s9_owner_only.pdf", "S9", s1_pages, owner_password_only=True))
    write("s9_truncated.pdf", s1[: len(s1) // 3])
    docs.append(_doc_entry("s9_truncated.pdf", "S9", s1_pages, expected_error="corrupt"))

    # S10 -- /Rotate 90, offset CropBox, shifted MediaBox, content upside down.
    s10, s10_pages = _rotated_cropped_doc(seed, prof)
    write("s10_rotate_crop_content.pdf", s10)
    docs.append(_doc_entry("s10_rotate_crop_content.pdf", "S10", s10_pages))

    # S11 -- a line of text in an optional-content layer that is off.
    s11, s11_pages = _hidden_layer_doc(seed)
    write("s11_hidden_layer.pdf", s11)
    docs.append(_doc_entry("s11_hidden_layer.pdf", "S11", s11_pages))

    manifest = {"generator": "tests/pdf_synth.py", "seed": seed, "profile": profile,
                "page_size_pt": [PAGE_W, PAGE_H], "documents": docs}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    return manifest


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("out_dir")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--profile", choices=sorted(PROFILES), default="full")
    args = ap.parse_args()
    m = build_corpus(args.out_dir, seed=args.seed, profile=args.profile)
    print(f"{len(m['documents'])} documents -> {args.out_dir}")
