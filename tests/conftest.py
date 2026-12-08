"""Shared fixtures for the DICOMProcessor characterisation suite (Phase 0a).

These tests pin *current* behaviour so the Phase 3/4 refactor can be shown not
to change it.  They assert on the **audit log** rather than on pixels: the audit
log is the stable contract, it is what gets reviewed operationally, and it does
not shift when an unrelated encoding detail changes.

No PaddleOCR and no GLiNER.  ``StubOCR`` and ``StubPII`` stand in for the two
model-backed components, so the whole suite runs in milliseconds and is
deterministic.  A processor is built with ``enable_ocr=False`` (which skips both
model loads entirely) and the stubs are injected afterwards.
"""
from __future__ import annotations

import logging

import numpy as np
import pydicom
import pytest
from pydicom.dataset import Dataset, FileDataset, FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian, generate_uid

from deid_lab.processors.dicom import DICOMProcessor
from deid_lab.redaction.ocr_pii import TextBox
from deid_lab.types import (
    ActionType,
    HeaderAction,
    Recipe,
    RegexRemoval,
)

SECONDARY_CAPTURE_SOP = "1.2.840.10008.5.1.4.1.1.7"


def pytest_collection_modifyitems(config, items):
    """Skip ``@pytest.mark.models`` tests unless DEID_MODEL_TESTS=1 (see model_tests)."""
    import os

    from model_tests import skip_model_tests

    skip_model_tests(items, os.environ)


# ───────────────────────────────────────────────────────────────────────────
# Synthetic DICOM builder
# ───────────────────────────────────────────────────────────────────────────
def make_dataset(
    *,
    rows: int = 64,
    cols: int = 128,
    frames: int = 1,
    samples: int = 1,
    dtype=np.uint8,
    photometric: str | None = None,
    patient_id: str | None = "PT001234",
    patient_name: str | None = "DOE^JANE",
    dates: dict | None = None,
    extra: dict | None = None,
    frame_fill=None,
) -> FileDataset:
    """Build a minimal but valid DICOM dataset in memory.

    Args:
        frames: 1 for single-frame; >1 sets NumberOfFrames.
        samples: 1 (monochrome) or 3 (RGB).
        photometric: overrides the default derived from *samples*.
        frame_fill: optional callable ``(frame_index) -> int`` giving each
            frame a distinct constant value, so tests can identify which
            frame the OCR stub was handed.
    """
    if photometric is None:
        photometric = "RGB" if samples == 3 else "MONOCHROME2"

    shape = [rows, cols] if samples == 1 else [rows, cols, samples]
    if frames > 1:
        shape = [frames] + shape

    arr = np.zeros(shape, dtype=dtype)
    if frame_fill is not None:
        for fi in range(frames):
            value = frame_fill(fi)
            if frames > 1:
                arr[fi] = value
            else:
                arr[...] = value

    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID = SECONDARY_CAPTURE_SOP
    meta.MediaStorageSOPInstanceUID = generate_uid()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    meta.ImplementationClassUID = generate_uid()

    ds = FileDataset("stub.dcm", Dataset(), file_meta=meta, preamble=b"\0" * 128)
    ds.SOPClassUID = SECONDARY_CAPTURE_SOP
    ds.SOPInstanceUID = meta.MediaStorageSOPInstanceUID
    ds.StudyInstanceUID = generate_uid()
    ds.SeriesInstanceUID = generate_uid()
    ds.Modality = "US"

    if patient_id is not None:
        ds.PatientID = patient_id
    if patient_name is not None:
        ds.PatientName = patient_name

    for tag, value in (dates or {}).items():
        setattr(ds, tag, value)
    for tag, value in (extra or {}).items():
        setattr(ds, tag, value)

    ds.Rows = rows
    ds.Columns = cols
    ds.SamplesPerPixel = samples
    ds.PhotometricInterpretation = photometric
    if samples == 3:
        ds.PlanarConfiguration = 0
    if frames > 1:
        ds.NumberOfFrames = frames
    bits = 8 if dtype == np.uint8 else 16
    ds.BitsAllocated = bits
    ds.BitsStored = bits
    ds.HighBit = bits - 1
    ds.PixelRepresentation = 0
    ds.PixelData = arr.tobytes()

    return ds


def write_dataset(ds: FileDataset, path) -> str:
    """Persist a dataset to *path* and return the path as a string."""
    ds.save_as(str(path), enforce_file_format=True)
    return str(path)


def dataset_bytes(ds: FileDataset) -> bytes:
    """Serialise a dataset to Part 10 bytes (with preamble + DICM)."""
    import io

    buf = io.BytesIO()
    ds.save_as(buf, enforce_file_format=True)
    return buf.getvalue()


# ───────────────────────────────────────────────────────────────────────────
# Stubs for the two model-backed components
# ───────────────────────────────────────────────────────────────────────────
class StubOCR:
    """Stand-in for OCREngine.

    Returns a fixed set of boxes for every frame and records what it was
    handed, so a test can assert *which* frames were OCR'd and how often.
    """

    def __init__(self, boxes=None, per_call_boxes=None):
        self._boxes = boxes if boxes is not None else [
            TextBox(x=4, y=8, width=40, height=12, text="05 NOV 03"),
            TextBox(x=4, y=40, width=30, height=10, text="HR 72"),
        ]
        self._per_call_boxes = per_call_boxes
        self.calls: list[dict] = []
        self.enhanced_small_text = False

    def extract_text_boxes(self, image: np.ndarray):
        self.calls.append(
            {
                "shape": tuple(image.shape),
                "dtype": str(image.dtype),
                "mean": float(np.mean(image)) if image.size else 0.0,
            }
        )
        if self._per_call_boxes is not None:
            index = min(len(self.calls) - 1, len(self._per_call_boxes) - 1)
            source = self._per_call_boxes[index]
        else:
            source = self._boxes
        # Hand back fresh objects: the pipeline mutates pii_type in place.
        return [
            TextBox(
                x=b.x, y=b.y, width=b.width, height=b.height,
                text=b.text,
                candidates=list(b.candidates) if b.candidates else None,
            )
            for b in source
        ]

    @property
    def call_count(self) -> int:
        return len(self.calls)

    @property
    def frame_means(self) -> list[float]:
        return [c["mean"] for c in self.calls]


class StubPII:
    """Stand-in for PIIDetector: month tokens are PII, nothing else is."""

    MONTHS = ("JAN", "FEB", "MAR", "APR", "MAY", "JUN",
              "JUL", "AUG", "SEP", "OCT", "NOV", "DEC")

    def __init__(self, label="DATE_TEXT"):
        self.label = label
        self.queries: list[str] = []
        self.use_gliner = False
        self.use_builtin_patterns = False
        self.custom_pii_patterns = {"DATE_TEXT": "<stub>"}

    def detect_pii(self, text: str):
        self.queries.append(text)
        if not text:
            return None
        upper = text.upper()
        return self.label if any(m in upper for m in self.MONTHS) else None


# ───────────────────────────────────────────────────────────────────────────
# Processor factory
# ───────────────────────────────────────────────────────────────────────────
def build_processor(
    recipe: Recipe | None = None,
    *,
    ocr=None,
    pii=None,
    enable_ocr: bool = True,
    **kwargs,
):
    """Build a DICOMProcessor with stubbed models.

    Constructed with ``enable_ocr=False`` so neither PaddleOCR nor GLiNER is
    imported, then the flag and the stubs are set directly.
    """
    processor = DICOMProcessor(recipe or Recipe(), enable_ocr=False, **kwargs)
    processor.enable_ocr = enable_ocr
    if enable_ocr:
        processor.ocr_engine = ocr if ocr is not None else StubOCR()
        processor.pii_detector = pii if pii is not None else StubPII()
    return processor


# ───────────────────────────────────────────────────────────────────────────
# Recipe helpers
# ───────────────────────────────────────────────────────────────────────────
def recipe_with(blank=(), set_year=(), remove=()) -> Recipe:
    """Build a Recipe from tag-name collections."""
    return Recipe(
        header_actions=[
            *[HeaderAction(tag_name=t, action_type=ActionType.BLANK) for t in blank],
            *[
                HeaderAction(tag_name=t, action_type=ActionType.REPLACE,
                             value="func:set_year")
                for t in set_year
            ],
        ],
        regex_removals=[RegexRemoval(pattern=p) for p in remove],
    )


# ───────────────────────────────────────────────────────────────────────────
# Fixtures
# ───────────────────────────────────────────────────────────────────────────
@pytest.fixture(autouse=True)
def _restore_library_logging():
    """Undo whatever a test did to the ``deid_lab`` logger.

    ``configure_logging`` is idempotent but **not reversible**: it replaces the
    logger's handlers and sets ``propagate = False`` so a host application's
    handlers do not double-print. Any test that invokes the CLI calls it, and
    from then on ``caplog`` sees nothing from ``deid_lab.*`` -- because caplog
    captures at the root and propagation is what gets records there.

    That produced two failures in ``test_recipe_filter_typing.py`` when
    Phase 4c added a CLI preflight test: both passed alone, both failed in the
    full suite, and the assertion was ``assert 'names no list' in ''``. Nothing
    about that message points at logging configuration three files away.

    Autouse and unconditional, because the hazard belongs to the logger rather
    than to any one test, and the cost is copying a short list.
    """
    library = logging.getLogger("deid_lab")
    saved = (library.level, library.propagate, list(library.handlers))
    try:
        yield
    finally:
        library.setLevel(saved[0])
        library.propagate = saved[1]
        library.handlers[:] = saved[2]


#: What ``deid-lab scan`` writes to the working directory when it is given no
#: ``--pii-output`` (cli.py: ``detected_text_<run_id>.csv``).
STRAY_SCAN_CSV = "detected_text_*.csv"


@pytest.fixture(autouse=True)
def _no_scan_csv_left_in_the_working_directory():
    """A test may not leave ``detected_text_*.csv`` where it started (7-2).

    ``scan`` without ``--pii-output`` writes its CSV to the working directory
    -- by design, and the command is not changed for it. Six tests invoked it
    from wherever pytest was started, so each full run left about seven of
    these in the checkout (21 had piled up by Phase 4a and were recycled by
    hand). They hold detected text, which on real input is PHI, and nothing
    told anyone. A test that wants the default name runs in a folder of its
    own: ``monkeypatch.chdir(tmp_path)`` or click's ``isolated_filesystem``.

    The folder is the one the test **started** in: one that moved into a
    temporary folder is allowed to write there.
    """
    import pathlib

    here = pathlib.Path.cwd()
    before = set(here.glob(STRAY_SCAN_CSV))
    yield
    left = sorted(p.name for p in set(here.glob(STRAY_SCAN_CSV)) - before)
    assert not left, (
        f"this test left {len(left)} {STRAY_SCAN_CSV} file(s) in the folder it started "
        f"in -- run the scan in tmp_path (monkeypatch.chdir, or pass --pii-output)")


@pytest.fixture(autouse=True)
def _no_uid_secret_from_the_shell(monkeypatch):
    """Every test starts with ``DEID_UID_SECRET`` unset (2026-12-07).

    A key exported in the shell that runs pytest would otherwise turn random
    generated UIDs repeatable and change preflight rows 15 and 30. A test
    that wants a key sets one with ``monkeypatch.setenv``.
    """
    monkeypatch.delenv("DEID_UID_SECRET", raising=False)


@pytest.fixture
def stub_ocr():
    return StubOCR()


@pytest.fixture
def stub_pii():
    return StubPII()


@pytest.fixture
def read_back():
    """Read a written DICOM back from disk, forcing past any missing preamble."""

    def _read(path):
        return pydicom.dcmread(str(path), force=True)

    return _read


# ───────────────────────────────────────────────────────────────────────────
# Reading a run's audit back
#
# Audit files are named after the run that wrote them --
# ``<run_id>_audit.jsonl`` -- so a test cannot open one by a fixed name. These
# find every run in a directory, which is also what ``ReportGenerator`` does.
#
# ⚠️ The glob deliberately matches the unstamped ``audit.jsonl`` too. That is
# the legacy shape written before runs were named, it exists in audit
# directories on the secure machine, and tests that construct one by hand are
# exercising the compatibility path rather than lagging behind.
# ───────────────────────────────────────────────────────────────────────────
def audit_records(audit_dir, *, recursive=False):
    """Every per-file audit record under *audit_dir*, oldest run first."""
    import json as _json
    from pathlib import Path as _Path

    root = _Path(audit_dir)
    finder = root.rglob if recursive else root.glob
    paths = sorted(finder("*audit.jsonl"),
                   key=lambda p: (p.name != "audit.jsonl", p.name))
    records = []
    for path in paths:
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                records.append(_json.loads(line))
    return records


def job_records(audit_dir, *, recursive=False):
    """Every job record under *audit_dir*. One per run."""
    import json as _json
    from pathlib import Path as _Path

    root = _Path(audit_dir)
    finder = root.rglob if recursive else root.glob
    return [_json.loads(p.read_text(encoding="utf-8"))
            for p in sorted(finder("*job.json"))]


def audit_paths(audit_dir, *, recursive=False):
    """The audit files themselves, for existence and absence assertions."""
    from pathlib import Path as _Path

    root = _Path(audit_dir)
    finder = root.rglob if recursive else root.glob
    return sorted(finder("*audit.jsonl"))
