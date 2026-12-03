"""Pixel redaction using PaddleOCR and GLiNER for PII detection."""
from __future__ import annotations

import logging
import os
import re
import sys
import traceback
import json
import warnings
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import cv2

from deid_lab.redaction.fill import resolve_for
from deid_lab.types import FillColor, PixelScope
from deid_lab.utils.date_text import MONTH_NAME_DATE_RE
import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class TextBox:
    """Detected text box with PII classification.

    ``candidates`` holds alternative OCR readings of the same region, produced
    by :class:`OCREngine` in enhanced-small-text mode.  Classification treats
    them as a union: if *any* reading is PII, the box is PII.  This matters for
    text near the OCR resolution floor, where a single reading is unreliable
    (e.g. a 10px-tall "NOV" read variously as "NOY" or "NOW").

    ``confidence`` is PaddleOCR's recognition score for ``text``, as a plain
    Python float, from the standard path only -- the enhanced path keeps
    several readings and no single score describes them, so it leaves None.
    None also means the score could not be read. It is the **last** field so
    that positional construction of the older fields still lines up.
    """

    x: int
    y: int
    width: int
    height: int
    text: str
    pii_type: Optional[str] = None
    candidates: Optional[List[str]] = None
    confidence: Optional[float] = None


def _as_confidence(value) -> Optional[float]:
    """PaddleOCR's score as a Python float, or None if it is not a number.

    PaddleOCR hands back ``np.float32``, which ``json`` refuses to serialise.
    A score that will not convert gives None rather than raising: the call
    sits inside ``_extract_standard``'s catch-all, so one malformed score
    would otherwise drop **every** box on the page.
    """
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


# Default recognition variant: a single plain reading, no binarisation and no
# inversion.  Neutral on purpose -- the library ships no dataset-specific
# tuning.  See TESTED_SMALL_TEXT_CONFIG below for a calibrated alternative.
NEUTRAL_REC_VARIANTS = (
    {"name": "lanczos", "interp": cv2.INTER_LANCZOS4, "invert": False},
)

# Recognition variants calibrated on burned-in ultrasound date overlays
# (~100x10px, light on dark).  Ordered by measured reliability:
#
#   lanczos+otsu       4/4 files
#   cubic+otsu         3/4
#   lanczos+paddlebin  2/4
#   nearest            1/4
#   plain lanczos / plain cubic / no-invert   0/4
#
# Binarising BEFORE any resampling is the decisive step: anti-aliased stroke
# edges are what made a 10px "NOV" read variously as "NOY" or "NOW".  One
# file succeeded on lanczos+otsu alone, so the union of variants is
# load-bearing rather than redundancy.
TESTED_REC_VARIANTS = (
    {"name": "lanczos+otsu", "interp": cv2.INTER_LANCZOS4, "otsu": True},
    {"name": "cubic+otsu", "interp": cv2.INTER_CUBIC, "otsu": True},
    {"name": "lanczos+paddlebin", "interp": cv2.INTER_LANCZOS4, "paddle_bin": True},
)

# Calibrated settings for the case above.  NOT applied automatically -- pass
# it in explicitly, e.g.::
#
#     from deid_lab.redaction.ocr_pii import TESTED_SMALL_TEXT_CONFIG
#     DICOMProcessor(..., enhanced_small_text=True,
#                    ocr_enhanced_config=TESTED_SMALL_TEXT_CONFIG)
#
# det_upscale=3.0 was tuned for 640x480 frames with ~10px text; 5x lost
# detection entirely.  Larger frames likely want a smaller factor, so
# re-check it if your frame sizes differ.
TESTED_SMALL_TEXT_CONFIG = {
    "det_upscale": 3.0,
    "det_invert": True,
    "det_drop_score": 0.1,
    "rec_variants": TESTED_REC_VARIANTS,
}


class OCRFailed(RuntimeError):
    """OCR crashed, as opposed to finding no text. Raised only when strict.

    Without ``strict`` both read as ``[]`` -- defect #38 -- which is why a
    review pipeline that must tell "blank page" from "page not read" opts in.
    The original exception is ``__cause__``.
    """


#: Every PaddleOCR this module builds gets these last, so nothing overrides
#: them. PDF pipeline 4b-S: PaddleOCR's default ``show_log=True`` logs every
#: setting at each build -- model folders under the user's home folder, so
#: the user name, among them -- and a line per OCR call. ⚠️ PaddleOCR 2.10
#: accepts a misspelt key silently, so the spelling is checked by a test.
_PADDLE_FIXED = {"show_log": False}

#: :meth:`OCREngine.recognize_crops` hands PaddleOCR at most this many crops
#: per call. PDF pipeline 4b-M, measured by the planner as Windows commit
#: charge: 54 crops in one call reserved +4.46 GB, in calls of six +0.74 GB.
RECOGNITION_CHUNK = 6


def _release(paddle, parts) -> None:
    """Clear the temporary memory of *paddle*'s predictors named in *parts*.

    ``clear_intermediate_tensor()`` then ``try_shrink_memory()`` on each
    ``paddle.<part>.predictor`` that exists. Never raises: a missing
    predictor is skipped, a failing call logged at DEBUG.
    """
    if paddle is None:
        return
    for part in parts:
        predictor = getattr(getattr(paddle, part, None), "predictor", None)
        if predictor is None:
            continue
        for call in ("clear_intermediate_tensor", "try_shrink_memory"):
            try:
                getattr(predictor, call)()
            except Exception as exc:  # noqa: BLE001 -- best effort, by design
                logger.debug("OCREngine: %s.%s failed (%s)", part, call,
                             type(exc).__name__)


def _quiet_paddle_import() -> None:
    """Hide the one warning importing paddle gives on a machine without ccache.

    Python prints a warning with its source file's path -- here the venv's,
    under the user's home folder. Narrow on purpose: that message, that
    category, from paddle's extension utilities; nothing else. Adding an
    identical filter again replaces it, so calling this per engine adds one.
    """
    warnings.filterwarnings("ignore", message=r"No ccache found",
                            category=UserWarning,
                            module=r"paddle\.utils\.cpp_extension")


class OCREngine:
    """Wrapper for PaddleOCR text detection.

    By default this performs a single PaddleOCR pass with library defaults.

    Setting ``enhanced_small_text=True`` switches to a two-pass strategy for
    text near the detection/recognition floor:

    1. **Detect** on an upscaled, inverted copy of the image.  Detection and
       recognition want different scales, and PaddleOCR's own resize obeys
       ``det_limit_side_len``, so the limit is raised to match the upscale.
       Boxes are mapped back to original coordinates.
    2. **Recognise** each box by cropping from the *original* image and
       scaling once to the recogniser's native input height (48px).  The
       recogniser always crops from the original and resizes to 48 with
       INTER_LINEAR, so upscaling the whole frame does not help it -- and
       overshooting 48 means it downscales again, discarding detail.

    Several preprocessing variants are recognised per box and all readings are
    kept in ``TextBox.candidates``.

    The enhanced path requires **both** ``enhanced_small_text=True`` and a
    non-empty ``enhanced_config``; either alone leaves the standard path in
    place and logs a warning::

        OCREngine(enhanced_small_text=True,
                  enhanced_config=TESTED_SMALL_TEXT_CONFIG)

    This mode is markedly slower and detects more text overall, so it also
    raises the false-positive rate.  Validate against known-good files before
    enabling it on a large set.
    """

    def __init__(
        self,
        use_gpu: bool = False,
        enhanced_small_text: bool = False,
        enhanced_config: Optional[dict] = None,
        *,
        det_limit_side_len: Optional[int] = None,
        drop_score: Optional[float] = None,
        strict: bool = False,
    ):
        """Initialize OCR engine (CPU-only by default).

        The enhanced path activates only when ``enhanced_small_text`` is True
        **and** a non-empty ``enhanced_config`` is supplied.  Requiring both
        prevents the failure mode where the toggle is on but no tuning was
        passed -- the run would look "enhanced" while behaving almost exactly
        like the default path.  Mismatched arguments are logged as warnings
        rather than silently ignored.

        Args:
            use_gpu: Use GPU for OCR.
            enhanced_small_text: Request the two-pass small-text path.
            enhanced_config: Settings for that path.  Recognised keys, with
                the fallback used when a key is absent:

                ``det_upscale`` (1.0)
                    Detection-pass upscale factor.
                ``det_invert`` (False)
                    Invert for detection.  Helps light-on-dark text, since
                    the models are trained mostly on dark-on-light.
                ``det_drop_score`` (None)
                    Recognition-confidence floor for the detection engine.
                    None leaves PaddleOCR's default (0.5).  Low values stop
                    marginal boxes being silently discarded.
                ``rec_target_height`` (48)
                    Crop height fed to the recogniser.  Must match
                    PaddleOCR's ``rec_image_shape`` height or the recogniser
                    resamples again and undoes the scaling.
                ``rec_pad`` (3)
                    Pixels of margin around each crop.
                ``rec_variants`` (:data:`NEUTRAL_REC_VARIANTS`)
                    Preprocessing variants recognised per box.

                :data:`TESTED_SMALL_TEXT_CONFIG` is a calibrated set.
            det_limit_side_len: PaddleOCR's detection resize limit. None
                leaves its default of 960, which downscales a 200-DPI letter
                page (1700x2200) to ~43% before detection and loses small
                print. Positive int.
            drop_score: PaddleOCR's recognition-confidence floor. None leaves
                its default of 0.5, below which readings are discarded
                outright -- faint print and handwriting among them. 0 keeps
                everything; ``TextBox.confidence`` then carries the score.
                Between 0 and 1.
            strict: Raise :class:`OCRFailed` where a failure would otherwise
                return ``[]``. ⚠️ The default keeps defect #38: a crash and a
                blank page are indistinguishable except in the ERROR log.

        The last three are keyword-only and all default to today's
        behaviour: ``None`` passes nothing to PaddleOCR, so
        ``DICOMProcessor``'s engine is built as before. They reach
        **every** PaddleOCR this class builds -- see :meth:`_build` for how
        they combine with the enhanced path's own settings.

        Every PaddleOCR this class builds also gets ``show_log=False``
        (PDF pipeline 4b-S, DICOM included), which no option overrides:
        PaddleOCR's default logs every setting, model folders under the
        user's home folder among them. OCR results are unchanged.
        """
        self.use_gpu = use_gpu
        self.strict = bool(strict)
        # Only what was asked for. PaddleOCR 2.10 accepts unknown keywords
        # silently, so passing None-valued keys would be harmless today --
        # but "nothing passed" is the only form that is provably today's
        # behaviour, whatever the library version.
        self._paddle_extra: Dict[str, object] = {}
        if det_limit_side_len is not None:
            if (isinstance(det_limit_side_len, bool)
                    or not isinstance(det_limit_side_len, (int, np.integer))
                    or det_limit_side_len <= 0):
                raise ValueError(
                    "det_limit_side_len must be a positive int, got "
                    f"{det_limit_side_len!r}"
                )
            self._paddle_extra["det_limit_side_len"] = int(det_limit_side_len)
        if drop_score is not None:
            if (isinstance(drop_score, bool)
                    or not isinstance(drop_score, (int, float, np.integer,
                                                   np.floating))
                    or not 0 <= drop_score <= 1):   # NaN fails this too
                raise ValueError(
                    f"drop_score must be between 0 and 1, got {drop_score!r}"
                )
            self._paddle_extra["drop_score"] = float(drop_score)

        cfg = dict(enhanced_config or {})

        # Both are required -- see the docstring.
        self.enhanced_small_text = bool(enhanced_small_text) and bool(cfg)
        if enhanced_small_text and not cfg:
            logger.warning(
                "OCREngine: enhanced_small_text=True but no enhanced_config "
                "was supplied -- the enhanced path is DISABLED. Pass a config "
                "(e.g. TESTED_SMALL_TEXT_CONFIG) to enable it."
            )
        elif cfg and not enhanced_small_text:
            logger.warning(
                "OCREngine: enhanced_config was supplied but "
                "enhanced_small_text=False -- the config is IGNORED."
            )

        unknown = set(cfg) - {
            "det_upscale", "det_invert", "det_drop_score",
            "rec_target_height", "rec_pad", "rec_variants",
        }
        if unknown:
            logger.warning(
                "OCREngine: ignoring unrecognised enhanced_config key(s): %s",
                sorted(unknown),
            )

        drop = cfg.get("det_drop_score")
        self.det_upscale = float(cfg.get("det_upscale", 1.0))
        self.det_invert = bool(cfg.get("det_invert", False))
        self.det_drop_score = None if drop is None else float(drop)
        self.rec_target_height = int(cfg.get("rec_target_height", 48))
        self.rec_pad = int(cfg.get("rec_pad", 3))
        self.rec_variants = tuple(cfg.get("rec_variants") or NEUTRAL_REC_VARIANTS)
        self._det_engines: Dict[int, object] = {}
        self._rec_engine = None

        try:
            # Import torch first (if available) so its DLL paths are
            # configured before PaddleOCR/albumentations try to load it
            # indirectly.  Prevents WinError 127 on Windows.
            try:
                import torch  # noqa: F401
            except Exception:
                pass

            _quiet_paddle_import()           # before paddle is first imported
            from paddleocr import PaddleOCR

            try:
                self.ocr = PaddleOCR(**{
                    "use_angle_cls": True,
                    "lang": "en",
                    "use_gpu": use_gpu,
                    **self._paddle_extra,
                    **_PADDLE_FIXED,
                })
                logger.info("PaddleOCR initialized (GPU: %s)", use_gpu)
            except ValueError as e:
                if "use_gpu" in str(e):
                    # ⚠️ A second constructor: the extras and the fixed
                    # settings must be here too.
                    self.ocr = PaddleOCR(**{
                        "use_angle_cls": True, "lang": "en",
                        **self._paddle_extra, **_PADDLE_FIXED,
                    })
                    logger.info("PaddleOCR initialized (CPU-only fallback)")
                else:
                    raise
        except ImportError as exc:
            logger.error(
                "PaddleOCR import failed: %s. "
                "Install with: pip install 'paddleocr>=2.9.0' paddlepaddle",
                exc,
            )
            raise
        except Exception as exc:
            logger.error(
                "PaddleOCR initialization failed (%s): %s",
                type(exc).__name__,
                exc,
            )
            raise

        if self.enhanced_small_text:
            logger.info(
                "OCREngine: enhanced small-text mode ON "
                "(det %.1fx invert=%s drop=%s, variants: %s)",
                self.det_upscale, self.det_invert,
                "paddle-default" if self.det_drop_score is None
                else f"{self.det_drop_score:.2f}",
                ", ".join(v.get("name", "?") for v in self.rec_variants),
            )

    # ------------------------------------------------------------------
    # Engine construction for the enhanced path
    # ------------------------------------------------------------------
    def _build(self, **kwargs):
        """A PaddleOCR for the enhanced path, with the constructor's extras.

        Precedence, lowest first: library defaults, then
        ``det_limit_side_len`` / ``drop_score`` from the constructor, then
        *kwargs*. The enhanced path's own values win on purpose:

        - ``_det_engine`` sets ``det_limit_side_len`` to the upscaled image's
          longest side + 32. A caller's smaller limit would make PaddleOCR
          shrink the upscaled image straight back, cancelling the upscale;
          the computed value never shrinks it, so it is always right here.
        - ``_recognizer`` sets ``drop_score=0.0`` to keep every reading for
          the PII detector. A caller's floor would discard the very
          low-confidence variants the union rule exists to try.
        - ``det_drop_score`` from ``enhanced_config`` is the more specific
          setting for the detection engine, so it beats ``drop_score``.

        ⚠️ Applying the extras *after* kwargs would silently undo all three.

        ``show_log=False`` (4b-S) goes on last of all, so no kwargs can turn
        PaddleOCR's settings dump back on.
        """
        from paddleocr import PaddleOCR

        base = dict(use_angle_cls=True, lang="en", use_gpu=self.use_gpu)
        base.update(self._paddle_extra)
        base.update(kwargs)
        base.update(_PADDLE_FIXED)
        try:
            return PaddleOCR(**base)
        except (ValueError, TypeError):
            base.pop("use_gpu", None)
            return PaddleOCR(**base)

    def _det_engine(self, side_len: int):
        """Detection engine for a given ``det_limit_side_len`` (cached)."""
        if side_len not in self._det_engines:
            kwargs = {"det_limit_side_len": side_len}
            if self.det_drop_score is not None:
                kwargs["drop_score"] = self.det_drop_score
            self._det_engines[side_len] = self._build(**kwargs)
        return self._det_engines[side_len]

    def _recognizer(self):
        if self._rec_engine is None:
            # drop_score 0 -- keep every reading; the PII detector judges.
            self._rec_engine = self._build(drop_score=0.0)
        return self._rec_engine

    @staticmethod
    def _to_bgr(image: np.ndarray) -> np.ndarray:
        # predict_rec.resize_norm_img asserts a 3-channel input
        return image if image.ndim == 3 else cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)

    # ------------------------------------------------------------------
    def extract_text_boxes(self, image: np.ndarray) -> List[TextBox]:
        """Extract text boxes from image using PaddleOCR.

        A page with no text is ``[]`` in both modes. A failure is ``[]``
        too unless ``strict`` -- defect #38 -- in which case it raises
        :class:`OCRFailed`.
        """
        if self.ocr is None:
            logger.warning("OCR not available, skipping text extraction")
            if self.strict:
                raise OCRFailed("OCR engine not available")
            return []
        if self.enhanced_small_text:
            return self._extract_enhanced(image)
        return self._extract_standard(image)

    def _extract_standard(self, image: np.ndarray) -> List[TextBox]:
        """Single-pass extraction (library defaults).  Original behaviour."""
        try:
            try:
                results = self.ocr.ocr(image, cls=True)
            except TypeError:
                results = self.ocr.ocr(image)

            text_boxes: List[TextBox] = []
            if results:
                for line in results:
                    if line is None:
                        continue
                    for word_info in line:
                        points, (text, confidence) = word_info
                        x_coords = [p[0] for p in points]
                        y_coords = [p[1] for p in points]

                        x = int(min(x_coords))
                        y = int(min(y_coords))
                        width = int(max(x_coords) - x)
                        height = int(max(y_coords) - y)

                        text_boxes.append(
                            TextBox(
                                x=x, y=y, width=width, height=height,
                                text=text, candidates=[text],
                                confidence=_as_confidence(confidence),
                            )
                        )

            return text_boxes

        except Exception as e:
            logger.error("Error during OCR: %s", e)
            if self.strict:
                raise OCRFailed(f"OCR failed: {e}") from e
            return []   # ⚠️ defect #38: indistinguishable from a blank page

    def _detect_regions(self, image: np.ndarray) -> List[tuple]:
        """Detection pass.  Returns (x0, y0, x1, y1) in ORIGINAL coordinates."""
        scale = self.det_upscale
        big = image
        if scale != 1.0:
            big = cv2.resize(
                image, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC
            )
        # PaddleOCR's default limit_type='max' at 960 would immediately
        # downscale the upscaled image, cancelling the gain.
        side_len = int(max(big.shape[:2]) + 32)
        engine = self._det_engine(side_len)

        try:
            raw = engine.ocr(
                self._to_bgr(big), det=True, rec=False, inv=self.det_invert
            )
        except TypeError:
            raw = engine.ocr(self._to_bgr(big), det=True, rec=False)

        regions: List[tuple] = []
        for page in (raw or []):
            for points in (page or []):
                xs = [p[0] for p in points]
                ys = [p[1] for p in points]
                regions.append(
                    (min(xs) / scale, min(ys) / scale,
                     max(xs) / scale, max(ys) / scale)
                )
        return regions

    def _recognize_variants(self, image: np.ndarray, region: tuple) -> List[str]:
        """Recognise one region several ways.  Returns distinct readings."""
        x0, y0, x1, y1 = region
        img_h, img_w = image.shape[:2]
        xa = max(0, int(x0) - self.rec_pad)
        ya = max(0, int(y0) - self.rec_pad)
        xb = min(img_w, int(x1) + self.rec_pad)
        yb = min(img_h, int(y1) + self.rec_pad)
        base_crop = image[ya:yb, xa:xb]
        if base_crop.size == 0 or base_crop.shape[0] < 2:
            return []

        readings: List[str] = []
        recognizer = self._recognizer()
        for variant in self.rec_variants:
            try:
                crop = base_crop
                # Binarise at ORIGINAL resolution, before any resampling --
                # anti-aliased edges are what make small glyphs ambiguous.
                if variant.get("otsu"):
                    gray = (
                        crop if crop.ndim == 2
                        else cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
                    )
                    _, crop = cv2.threshold(
                        gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
                    )

                # One resample, straight to the recogniser's native height.
                h, w = crop.shape[:2]
                factor = self.rec_target_height / float(h)
                crop = cv2.resize(
                    crop,
                    (max(1, int(round(w * factor))), self.rec_target_height),
                    interpolation=variant.get("interp", cv2.INTER_LANCZOS4),
                )

                try:
                    raw = recognizer.ocr(
                        self._to_bgr(crop), det=False, rec=True, cls=False,
                        inv=variant.get("invert", True),
                        bin=bool(variant.get("paddle_bin", False)),
                    )
                except TypeError:
                    raw = recognizer.ocr(self._to_bgr(crop), det=False, rec=True)

                if raw and raw[0]:
                    text = raw[0][0][0]
                    if text and text not in readings:
                        readings.append(text)
            except Exception as exc:  # one variant failing must not abort
                logger.debug(
                    "Recognition variant %s failed: %s",
                    variant.get("name", "?"), exc,
                )
        return readings

    def _extract_enhanced(self, image: np.ndarray) -> List[TextBox]:
        """Two-pass extraction for small / low-contrast text."""
        try:
            regions = self._detect_regions(image)
            text_boxes: List[TextBox] = []
            for region in regions:
                readings = self._recognize_variants(image, region)
                if not readings:
                    continue
                x0, y0, x1, y1 = region
                # Match _extract_standard's arithmetic exactly: truncate the
                # minimum first, then derive width/height from it.
                x = int(x0)
                y = int(y0)
                text_boxes.append(
                    TextBox(
                        x=x, y=y,
                        width=int(x1 - x), height=int(y1 - y),
                        text=readings[0], candidates=readings,
                    )
                )
            return text_boxes
        except Exception as e:
            logger.error("Error during enhanced OCR: %s", e)
            if self.strict:
                raise OCRFailed(f"Enhanced OCR failed: {e}") from e
            return []   # ⚠️ defect #38: indistinguishable from a blank page

    # ------------------------------------------------------------------
    # Detection and recognition apart (PDF pipeline, page orientation)
    # ------------------------------------------------------------------
    def detect_text_regions(
        self, image: np.ndarray
    ) -> List[Tuple[float, float, float, float]]:
        """Where text is on *image*, without reading it.

        One detection pass on the main engine -- ``det=True, rec=False,
        cls=False`` -- so the constructor's ``det_limit_side_len`` applies.
        Each region is ``(x0, y0, x1, y1)`` in pixels of *image*: the extremes
        of PaddleOCR's quadrilateral, which is tilted when the text is.
        Greyscale is handed over as three channels.

        A page with no text is ``[]``. A failure is ``[]`` too, logged at
        ERROR, unless ``strict``, when it raises :class:`OCRFailed` with the
        original exception as ``__cause__``.

        Not used by the DICOM path; :meth:`extract_text_boxes` is unchanged.
        """
        if self.ocr is None:
            logger.warning("OCR not available, skipping text detection")
            if self.strict:
                raise OCRFailed("OCR engine not available")
            return []
        try:
            raw = self.ocr.ocr(self._to_bgr(image), det=True, rec=False, cls=False)
            regions: List[Tuple[float, float, float, float]] = []
            for page in (raw or []):
                for points in (page or []):
                    xs = [float(p[0]) for p in points]
                    ys = [float(p[1]) for p in points]
                    regions.append((min(xs), min(ys), max(xs), max(ys)))
            return regions
        except Exception as e:
            logger.error("Error during text detection: %s", e)
            if self.strict:
                raise OCRFailed(f"Text detection failed: {e}") from e
            return []

    def detect_text_quads(self, image: np.ndarray) -> List[Tuple[Tuple[float, float], ...]]:
        """Where text is on *image*, as PaddleOCR's quadrilaterals.

        :meth:`detect_text_regions` with the four corners kept -- in
        PaddleOCR's order, top-left, top-right, bottom-right, bottom-left --
        rather than reduced to their extremes, so a slanted line can be cut
        out along its own slant (PDF pipeline 4b-2b: an axis-aligned crop of
        a line skewed 2.6 degrees takes in its neighbours). Each corner is
        ``(x, y)`` in pixels of *image*, Python floats.

        Same call, same failures: ``[]`` for no text; a failure ``[]``
        (logged at ERROR) unless ``strict``, when it raises
        :class:`OCRFailed` with the original exception as ``__cause__``. A
        quadrilateral without four corners is a failure. Not used by the
        DICOM path.
        """
        if self.ocr is None:
            logger.warning("OCR not available, skipping text detection")
            if self.strict:
                raise OCRFailed("OCR engine not available")
            return []
        try:
            raw = self.ocr.ocr(self._to_bgr(image), det=True, rec=False, cls=False)
            quads: List[Tuple[Tuple[float, float], ...]] = []
            for page in (raw or []):
                for points in (page or []):
                    if len(points) != 4:
                        raise ValueError(f"a text region with {len(points)} corners")
                    quads.append(tuple((float(p[0]), float(p[1])) for p in points))
            return quads
        except Exception as e:
            logger.error("Error during text detection: %s", e)
            if self.strict:
                raise OCRFailed(f"Text detection failed: {e}") from e
            return []

    def recognize_crops(
        self, crops: List[np.ndarray]
    ) -> List[Tuple[str, Optional[float]]]:
        """Read each crop as it is: ``(text, confidence)`` per crop, in order.

        *crops* may be any sequence of HxW or HxWx3 ``uint8`` arrays.

        Recognition only, in batched calls on the main engine -- ``det=False,
        rec=True, cls=False`` with a list of at most :data:`RECOGNITION_CHUNK`
        (6) crops, in order: one call with 54 crops reserved six times the
        memory (4b-M). The recogniser's temporary memory is cleared after
        each call -- PaddleOCR keeps a reservation per input shape, and
        every call is a new width. ⚠️ No crop is turned:
        PaddleOCR's full path turns any crop 1.5 times taller than wide by 90
        degrees before reading it, which makes a sideways page read like an
        upright one -- the opposite of what page orientation needs.

        A crop under 4 pixels on either side gives ``("", None)`` and is not
        handed to PaddleOCR; if none is left, PaddleOCR is not called at all.
        Greyscale crops go as three channels, views as contiguous copies.
        ``confidence`` is a Python float, or None if it could not be read.

        A failure -- including a reply with the wrong number of readings --
        is ``[]``, logged at ERROR, unless ``strict``, when it raises
        :class:`OCRFailed` with the original exception as ``__cause__``.
        """
        results: List[Tuple[str, Optional[float]]] = [("", None)] * len(crops)
        usable = [i for i, crop in enumerate(crops) if min(crop.shape[:2]) >= 4]
        if not usable:
            return results
        if self.ocr is None:
            logger.warning("OCR not available, skipping text recognition")
            if self.strict:
                raise OCRFailed("OCR engine not available")
            return []
        try:
            for start in range(0, len(usable), RECOGNITION_CHUNK):
                chunk = usable[start:start + RECOGNITION_CHUNK]
                batch = [np.ascontiguousarray(self._to_bgr(crops[i])) for i in chunk]
                raw = self.ocr.ocr(batch, det=False, rec=True, cls=False)
                readings = raw[0] if raw else None
                if readings is None or len(readings) != len(chunk):
                    got = "no" if readings is None else len(readings)
                    raise RuntimeError(f"{got} readings for {len(chunk)} crops")
                for i, (text, confidence) in zip(chunk, readings):
                    results[i] = (str(text), _as_confidence(confidence))
                # Each chunk's width is a new input shape, and PaddleOCR keeps
                # a reservation per shape: 258 crops of a 370-DPI form took
                # recognition from 3.9 to 8.0 GB of commit; cleared after
                # every chunk it stayed at 1.8 GB. Same readings; about a
                # fifth slower (227 crops: 53 s against 44 s) (4b-M).
                _release(self.ocr, ("text_recognizer",))
            return results
        except Exception as e:
            logger.error("Error during text recognition: %s", e)
            if self.strict:
                raise OCRFailed(f"Text recognition failed: {e}") from e
            return []

    def release_workspace(self) -> None:
        """Hand back the temporary memory PaddleOCR's predictors keep between calls.

        PDF pipeline 4b-M. Detection reserves ~0.62 GB per megapixel of the
        image and each engine keeps it; the planner measured paddle's
        ``clear_intermediate_tensor()`` returning about 20% after detection
        (``try_shrink_memory()`` nothing measurable), and clearing the
        recogniser after recognition taking one run from 6.0 to 1.9 GB.
        Both calls are made on the detector, recogniser and angle
        classifier of every PaddleOCR this engine has built -- the enhanced
        path's included -- that has them.

        Never raises: a missing predictor or a failing call is skipped
        (logged at DEBUG). The next OCR call works as before. Called by
        :meth:`deid_lab.pdf.memory.MemoryPolicy.after_page`; the DICOM path
        never calls it.
        """
        built = [self.ocr, *self._det_engines.values(), self._rec_engine]
        for paddle in built:
            _release(paddle, ("text_detector", "text_recognizer", "text_classifier"))


#: A small **example** set of PII regexes, used to seed
#: :attr:`PIIDetector.custom_pii_patterns`.
#:
#: These are examples, not a privileged baseline. Phase 6d collapsed what used
#: to be two dictionaries -- "built-in" and "custom" -- into one, because there
#: was never a real distinction: both are regexes for the PII GLiNER cannot
#: capture. Any of these may be replaced by supplying a pattern under the same
#: name, and the whole set can be dropped with ``use_builtin_patterns=False``.
#:
#: ⚠️ ``ZIP`` matches any five-digit number and ``MRN`` any six-to-ten digit
#: run. On a burned-in overlay dense with measurements that is broad, and it is
#: the first thing to narrow for a site whose reports read badly.
DEFAULT_PII_PATTERNS: Dict[str, str] = {
    # Defect #41: a single space is a separator too. PHONE allowed only "-",
    # "." or nothing, so "(919) 555-0155" -- how most people write a US
    # number -- and "555 123 4567" matched nothing.
    "PHONE": r"\b(?:\+?1[-. ]?)?\(?[0-9]{3}\)?[-. ]?[0-9]{3}[-. ]?[0-9]{4}\b",
    "SSN": r"\b(?!000|666|9\d{2})\d{3}[-.]?(?!00)\d{2}[-.]?(?!0000)\d{4}\b",
    "EMAIL": r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b",
    "ZIP": r"\b\d{5}(?:-\d{4})?\b",
    "DATE_OF_BIRTH": (
        r"\b(?:19|20)\d{2}[-/]?(?:0[1-9]|1[0-2])[-/]?(?:0[1-9]|[12]\d|3[01])\b"
        r"|\b(?:0[1-9]|1[0-2])[-/]?(?:0[1-9]|[12]\d|3[01])[-/]?(?:19|20)?\d{2}\b"
    ),
    # A month NAME with a number attached: 05NOV03, 5-Nov-2003, Nov 5 2003.
    #
    # Added in Phase 6c. Nothing caught these: DATE_OF_BIRTH is all-numeric,
    # MRN needs 6-10 digits, and GLiNER returns a date for "05 NOV 03" but
    # nothing at all for "05NOV03" -- so OCR losing the spaces, which it
    # routinely does, was enough to leave a date on the image while the run
    # reported success.
    #
    # ⚠️ The pattern is shared with utils.date_text, not copied. A second
    # spelling of "what looks like a date" is a second thing to keep in step,
    # and the boundary rules here are subtle: a bare month token must NOT
    # match, or "MV Dec Slope" -- mitral-valve deceleration -- gets blacked
    # out.
    "DATE_TEXT": MONTH_NAME_DATE_RE.pattern,
    # PATIENT_ID sits before MRN since #39: first match wins, and the generic
    # MRN now also matches digits glued to letters, so it would claim
    # PT001234's digits and relabel it. The specific pattern goes first, as
    # supplied patterns already do.
    "PATIENT_ID": r"\bPT\d{6,8}\b|ID\s*:?\s*\d{6,10}\b",
    # ⚠️ Defect #39: "no digit either side", not \b. OCR glues a label to its
    # value -- MRN 22618841 reads as MRN22618841 -- and there is no word
    # boundary between N and 2, so \b\d{6,10}\b missed every one (5 of 5 on
    # the PDF pipeline's small-print sweep; GLiNER missed them too). The
    # digit lookarounds still refuse to slice an MRN out of a longer run.
    "MRN": r"(?<!\d)\d{6,10}(?!\d)",
}


# ── Every entity, every match: the PDF review's question (Phase 4a-2) ──────
# Imported here, not at the top, so this block is self-contained: Phase 3
# edits OCREngine in this file in parallel.
import numbers  # noqa: E402
import operator  # noqa: E402
from typing import Sequence  # noqa: E402

#: What GLiNER is asked to find -- :meth:`PIIDetector.detect_pii`'s list,
#: moved here verbatim so ``detect_pii`` and ``find_pii`` cannot drift apart.
GLINER_LABELS: Tuple[str, ...] = (
    "name",
    "address",
    "social security number",
    "phone number",
    "email address",
    "medical record number",
    "vehicle identification number",
    "vin",
    "license plate number",
    "url",
    "ip address",
    "health plan id",
    "insurance id",
    "account id",
    "certificate number",
    "license number",
    "date",
    "date of birth",
    "zip code",
    "postal code",
    "zip",
    "id",
    "city",
    "state",
    "country",
    "province",
    "nationality",
)
#: ``detect_pii``'s threshold, which ``find_pii`` shares.
GLINER_THRESHOLD = 0.5
#: Since 2026-12-01 both are the **defaults** of ``detect_pii`` -- the DICOM
#: pipeline's call -- which takes its own through ``PIIDetector(gliner_labels=,
#: gliner_threshold=)`` (``--gliner-labels`` / ``--gliner-threshold``). The PDF
#: review's ``find_pii`` / ``find_pii_many`` always use these constants
#: (operator: DICOM only).


def check_gliner_labels(labels) -> Tuple[str, ...]:
    """*labels* as a tuple, or ``ValueError`` saying what is wrong with it.

    One rule for preflight (``RunConfig.validate``, check 24) and for
    :class:`PIIDetector`, which refuses the same values when it is built --
    without ``--strict`` a run starts despite a preflight error. A label list
    is a list (or tuple) of one or more non-blank strings, no two the same
    once case and surrounding spaces are ignored. A bare string is refused: it
    would be read one character at a time. The labels are kept as given.
    """
    if isinstance(labels, (str, bytes)) or not isinstance(labels, (list, tuple)):
        raise ValueError(
            f"a list of label strings is needed, not {type(labels).__name__}")
    labels = tuple(labels)
    if not labels:
        raise ValueError("the label list is empty, so GLiNER would find nothing")
    seen = set()
    for label in labels:
        if not isinstance(label, str) or not label.strip():
            raise ValueError(f"{label!r} is not a label: each must be non-blank text")
        key = label.strip().casefold()
        if key in seen:
            raise ValueError(f"{label!r} is in the list twice")
        seen.add(key)
    return labels


def check_gliner_threshold(threshold) -> float:
    """*threshold* as a float, or ``ValueError``: a number with 0 < t <= 1.

    Preflight's check 25 and :class:`PIIDetector` share it. ⚠️ ``True`` is an
    ``int`` to Python and would read as 1, so a bool is refused explicitly;
    NaN fails the range test by itself.
    """
    if isinstance(threshold, bool) or not isinstance(threshold, numbers.Real):
        raise ValueError(
            f"a number is needed, not {type(threshold).__name__}")
    if not 0 < threshold <= 1:
        raise ValueError(f"{threshold!r} is not above 0 and at most 1")
    return float(threshold)

#: GLiNER reads at most this many **words, by its own splitter** -- not
#: subword tokens -- and silently drops the rest (a Python warning only).
#: Measured by the planner: a planted name found at word 378, lost at 383.
GLINER_MAX_WORDS = 384
#: Longer text is read in chunks of this many words...
GLINER_CHUNK_WORDS = 352
#: ...each starting this many words before the previous one ended. Longer
#: than the model's widest span (``max_width`` 12), so an entity cut by one
#: chunk's end lies whole inside the next.
GLINER_CHUNK_OVERLAP = 32
#: GLiNER's own word splitter (its ``WhitespaceTokenSplitter``), used when a
#: model does not carry one: every punctuation mark is a word.
GLINER_WORD_PATTERN = re.compile(r"\w+(?:[-_]\w+)*|\S")


@dataclass(frozen=True)
class PiiSpan:
    """One finding: ``text[start:end]`` is ``label``.

    ``source`` is ``"gliner"`` (``score`` its confidence) or ``"pattern"``
    (``label`` the pattern's name, ``score`` None).
    """

    label: str
    start: int
    end: int
    source: str
    score: Optional[float]


@dataclass(frozen=True)
class PiiFindings:
    """Everything found in one text.

    ``spans``: GLiNER's, in model order (chunk by chunk), then every pattern's
    matches, patterns in dict order. ``gliner_ran`` is True only when GLiNER
    answered for the whole text; ``gliner_error`` names the exception type
    when it failed (the pattern spans are still there); ``chunks`` is how
    many pieces GLiNER was given (0 when it was not asked).

    ``torch_threads`` (4b-1, for the audit) is the thread count set
    immediately before the GLiNER call that answered for this text; None
    when the detector sets none (``PIIDetector(torch_threads=None)``, the
    default), torch is not installed, or GLiNER did not answer.
    """

    spans: Tuple[PiiSpan, ...]
    gliner_ran: bool
    gliner_error: Optional[str]
    chunks: int
    torch_threads: Optional[int] = None


class MalformedPrediction(ValueError):
    """GLiNER answered with something that is not a list of entities."""


NO_FINDINGS = PiiFindings(spans=(), gliner_ran=False, gliner_error=None, chunks=0)


def _word_bounds(model, text: str) -> List[Tuple[int, int]]:
    """``(start, end)`` of every word as *model* counts them."""
    splitter = getattr(getattr(model, "data_processor", None), "words_splitter", None)
    if callable(splitter):
        return [(int(start), int(end)) for _token, start, end in splitter(text)]
    return [m.span() for m in GLINER_WORD_PATTERN.finditer(text)]


def _gliner_chunks(model, text: str) -> List[Tuple[int, str]]:
    """``(offset, piece)`` for GLiNER: the text itself if it fits, else
    overlapping chunks of :data:`GLINER_CHUNK_WORDS` words."""
    words = _word_bounds(model, text)
    if len(words) <= GLINER_MAX_WORDS:
        return [(0, text)]
    step = GLINER_CHUNK_WORDS - GLINER_CHUNK_OVERLAP
    chunks, first = [], 0
    while True:
        last = min(first + GLINER_CHUNK_WORDS, len(words)) - 1
        start, end = words[first][0], words[last][1]
        chunks.append((start, text[start:end]))
        if last == len(words) - 1:
            return chunks
        first += step


def _checked_predictions(predictions, piece: str) -> List[PiiSpan]:
    """GLiNER's answer for one piece as spans, or :class:`MalformedPrediction`."""
    if not isinstance(predictions, list):
        raise MalformedPrediction(type(predictions).__name__)
    spans = []
    for p in predictions:
        if not isinstance(p, dict):
            raise MalformedPrediction(type(p).__name__)
        label = p.get("label")
        try:
            start, end = operator.index(p["start"]), operator.index(p["end"])
        except (KeyError, TypeError):
            start = end = None
        if not isinstance(label, str) or start is None or not 0 <= start < end <= len(piece):
            raise MalformedPrediction("an entity without a label or a span inside the text")
        try:
            score: Optional[float] = float(p["score"])
        except (KeyError, TypeError, ValueError):
            score = None
        spans.append(PiiSpan(label, start, end, "gliner", score))
    return spans


# ── torch's thread count, and which texts GLiNER reads (PDF pipeline, 4b-1) ──
# Imported here, not at the top, for the same reason as the block above:
# OCREngine is edited in this file in parallel.
from typing import Callable  # noqa: E402


def _thread_count(n) -> int:
    """*n* as a positive ``int``, or ``ValueError``. ``True`` is not a count."""
    if isinstance(n, bool):
        raise ValueError(f"a thread count must be a positive whole number, not {n!r}")
    try:
        count = operator.index(n)
    except TypeError:
        raise ValueError(
            f"a thread count must be a positive whole number, not {n!r}") from None
    if count < 1:
        raise ValueError(f"a thread count must be a positive whole number, not {n!r}")
    return count


def set_torch_threads(n: int) -> Optional[int]:
    """``torch.set_num_threads(n)``; the count before, or None without torch.

    ⚠️ Not once per process. Building a PaddleOCR engine sets
    ``OMP_NUM_THREADS=1``, and every engine build, detection, recognition and
    OCR call leaves torch at **one** thread -- each time. GLiNER one string at
    a time measured 0.30 s before PaddleOCR, 1.63 s after it and 0.43 s with 6
    threads set again (Plan Rev. 12). A count set once is undone by the next
    page's OCR, so :class:`PIIDetector` (``torch_threads=``) sets it
    immediately before every GLiNER batch, and before every single-string
    :meth:`PIIDetector.detect_pii` call the DICOM pipeline makes.

    *n* must be a positive whole number (``ValueError`` otherwise, checked
    before torch is touched).
    """
    count = _thread_count(n)
    try:
        import torch
    except ImportError:
        return None
    previous = torch.get_num_threads()
    torch.set_num_threads(count)
    return previous


#: A ``/`` between two digits, spaces allowed around it (``5/08``, ``4 / 5``).
_DIGIT_SLASH_DIGIT = re.compile(r"\d\s*/\s*\d")


def needs_gliner(text: str) -> bool:
    """Is *text* worth GLiNER's time? At least two letters, or at least four
    digits, or a ``/`` between digits.

    The PDF image scan's ``gliner_for`` rule (PDF pipeline, 4b): a box with
    fewer than two letters -- ``12``, ``3.5``, ``#3`` -- gets the regex
    patterns only. The four-digit exception is the correction to Phase 0's
    letters-only rule, which skipped ``4/5/66`` and ``555-O155`` and so
    changed two decisions; with it the planner measured 0 changed decisions
    on a 56-string numeric table and 867 corpus strings.

    ⚠️ Not zero everywhere: real GLiNER calls the bare decimals ``5.08`` and
    ``2.13`` (and ``1.04``, ``3.14``, ``5/08``) "date" just over its
    threshold (measured in 4b-1; see ``tests/test_pii_threads.py``). Decided
    2026-10-13: a short string with a ``/`` between digits -- ``5/08``,
    ``4/5``, ``4 / 5`` -- goes to GLiNER (it reads like a date); plain
    decimals like ``5.08`` still do not.

    Letters and digits are Unicode's (``str.isalpha`` / ``str.isdecimal``), so
    a name in any script reaches the model. They are counted apart: ``a12``
    is one letter and two digits, and is not enough.

    Its caller is :func:`deid_lab.pdf.image_scan.scan_image` (``lean=True``,
    the default); the text layer reads every line.
    """
    return (sum(map(str.isalpha, text)) >= 2 or sum(map(str.isdecimal, text)) >= 4
            or _DIGIT_SLASH_DIGIT.search(text) is not None)


class PIIDetector:
    """GLiNER-based PII detection (fallback to regex when unavailable)."""

    @staticmethod
    def _configure_windows_torch_dll_paths() -> None:
        """Ensure Windows loader can resolve torch DLL dependencies before import."""
        if os.name != "nt":
            return

        candidate_dirs = []
        venv_torch_lib = os.path.join(
            sys.prefix,
            "Lib",
            "site-packages",
            "torch",
            "lib",
        )
        if os.path.isdir(venv_torch_lib):
            candidate_dirs.append(venv_torch_lib)

        venv_scripts = os.path.join(sys.prefix, "Scripts")
        if os.path.isdir(venv_scripts):
            candidate_dirs.append(venv_scripts)

        existing_path = os.environ.get("PATH", "")
        new_path_parts = [path for path in candidate_dirs if path]
        if existing_path:
            new_path_parts.append(existing_path)
        os.environ["PATH"] = os.pathsep.join(new_path_parts)

        for dll_dir in candidate_dirs:
            try:
                os.add_dll_directory(dll_dir)
            except (AttributeError, OSError):
                pass

    def __init__(
        self,
        model_name: str = "E3-JSI/gliner-multi-pii-domains-v1",
        custom_patterns_path: Optional[str] = None,
        custom_patterns: Optional[Dict[str, str]] = None,
        use_gliner: bool = True,
        use_builtin_patterns: bool = True,
        torch_threads: Optional[int] = None,
        gliner_labels: Optional[Sequence[str]] = None,
        gliner_threshold: Optional[float] = None,
    ):
        """Initialize the PII detector.

        Two steps, and the second exists to serve the first: **GLiNER, then
        the regex patterns for the PII GLiNER cannot capture.**  The first
        match wins.

        There is **one** set of patterns, :attr:`custom_pii_patterns`. It is
        seeded with :data:`DEFAULT_PII_PATTERNS` -- a small example set, not a
        privileged one -- and anything supplied is merged over it by name, so
        a caller can add a pattern, replace one of the examples, or drop the
        examples entirely.

        Args:
            model_name: GLiNER model to load.
            custom_patterns_path: JSON file of ``{name: regex}`` patterns.
            custom_patterns: Patterns supplied directly.
            use_gliner: Load and use the GLiNER model.  Set False for a
                purely regex-driven run -- the model is then not loaded at
                all, which also saves its initialisation cost.  GLiNER
                labels short numeric strings (e.g. "5.08", "2.13") as dates,
                so disabling it markedly reduces false positives on images
                dense with measurements.
            use_builtin_patterns: Seed with :data:`DEFAULT_PII_PATTERNS`.
                Note ``ZIP`` matches any 5-digit number and ``MRN`` any 6-10
                digit number, which is broad on burned-in overlays -- narrow
                either by supplying a pattern under the same name, or set
                this False to start from nothing.
            torch_threads: Set torch to this many threads immediately before
                every GLiNER call -- each batch in :meth:`find_pii_many` /
                :meth:`find_pii`, and each :meth:`detect_pii` (the DICOM
                pipeline's call, since 2026-11-20) -- see
                :func:`set_torch_threads` for why once is not enough after
                PaddleOCR. None (the default here) never touches torch's
                count; the PDF review and the DICOM pipeline both pass 6.
            gliner_labels: What :meth:`detect_pii` -- the DICOM pipeline's
                call -- asks GLiNER to find. None (the default) means
                :data:`GLINER_LABELS`, today's 27. :meth:`find_pii` and
                :meth:`find_pii_many`, the PDF review's calls, ignore it and
                always ask for :data:`GLINER_LABELS` (operator: DICOM only).
                ``ValueError`` from :func:`check_gliner_labels` for an empty
                list, a blank or non-string label, or a repeated one.
            gliner_threshold: :meth:`detect_pii`'s GLiNER score threshold,
                ``0 < t <= 1``; None means :data:`GLINER_THRESHOLD` (0.5).
                DICOM only, as ``gliner_labels`` is. ``ValueError`` from
                :func:`check_gliner_threshold` otherwise.
        """
        self.use_gliner = False
        self.model = None
        self.use_builtin_patterns = bool(use_builtin_patterns)
        self.torch_threads: Optional[int] = (
            None if torch_threads is None else _thread_count(torch_threads))
        # Read from the module at call time, not bound as defaults, so the
        # constants stay the one place the defaults are written.
        self.gliner_labels: Tuple[str, ...] = check_gliner_labels(
            GLINER_LABELS if gliner_labels is None else gliner_labels)
        self.gliner_threshold: float = check_gliner_threshold(
            GLINER_THRESHOLD if gliner_threshold is None else gliner_threshold)

        # One dictionary. Supplied patterns go in first, then the examples
        # fill whatever names are left.
        #
        # Order is a choice and this is the useful one. A supplied pattern
        # under a new name is checked before the examples, so a specific rule
        # cannot be swallowed by a generic one -- ``MRN`` is ``\d{6,10}`` and
        # would otherwise claim half of them. A supplied pattern under an
        # existing name *replaces* that example rather than sitting beside it,
        # so a site that finds ``MRN`` too greedy can narrow it and keep the
        # other seven.
        self.custom_pii_patterns: Dict[str, str] = {}

        if custom_patterns:
            self._add_custom_patterns(custom_patterns)
        if custom_patterns_path:
            self._load_custom_patterns_file(custom_patterns_path)
        supplied = len(self.custom_pii_patterns)

        if self.use_builtin_patterns:
            for name, pattern in DEFAULT_PII_PATTERNS.items():
                self.custom_pii_patterns.setdefault(name, pattern)

        # Say what is actually loaded. A pattern file that failed to parse is
        # otherwise indistinguishable from one that was never supplied.
        logger.info(
            "PIIDetector: %d PII regex pattern(s) active -- %d supplied, "
            "%d example%s",
            len(self.custom_pii_patterns),
            supplied,
            len(self.custom_pii_patterns) - supplied,
            "" if self.use_builtin_patterns else " (examples disabled)",
        )

        if not use_gliner:
            logger.info(
                "PIIDetector: GLiNER DISABLED by configuration; model not loaded"
            )
            if not self.custom_pii_patterns:
                logger.error(
                    "PIIDetector: GLiNER is off and NO regex patterns are "
                    "loaded -- nothing can ever be detected as PII. "
                    "This will redact nothing."
                )
            return

        self._configure_windows_torch_dll_paths()

        logger.debug("GLiNER env: executable=%s", sys.executable)
        logger.debug("GLiNER env: cwd=%s", os.getcwd())
        logger.debug("GLiNER env: PYTHONHOME=%s", os.environ.get("PYTHONHOME"))
        logger.debug("GLiNER env: CONDA_PREFIX=%s", os.environ.get("CONDA_PREFIX"))
        path_value = os.environ.get("PATH", "")
        logger.debug("GLiNER env: PATH(head)=%s", path_value[:600])

        try:
            import torch

            logger.debug("GLiNER preflight: torch import OK (%s)", torch.__version__)
        except Exception as e:
            logger.warning(
                "GLiNER preflight: torch import failed (%s): %s",
                type(e).__name__,
                e,
            )

        try:
            from gliner import GLiNER

            logger.info("GLiNER import OK. Loading model: %s", model_name)
            self.model = GLiNER.from_pretrained(model_name)
            self.use_gliner = True
            logger.info("GLiNER initialized successfully: %s", model_name)
        except Exception as e:
            logger.warning(
                "GLiNER initialization failed (%s): %s",
                type(e).__name__,
                e,
            )
            logger.debug("Python: %s", sys.version)
            logger.debug("CWD: %s", os.getcwd())
            logger.debug("Traceback:\n%s", traceback.format_exc())

    def _add_custom_patterns(self, patterns: Dict[str, str]) -> None:
        """Validate and add custom regex patterns."""
        for pii_type, pattern in patterns.items():
            if not pii_type or not isinstance(pii_type, str):
                logger.warning("Skipping custom pattern with invalid pii_type: %s", pii_type)
                continue
            if pii_type.startswith("_"):
                # A comment key. JSON has no comments, and a pattern file is
                # exactly the kind of thing that needs one -- "these are
                # examples, rebuild per batch" belongs in the file, not only in
                # a README nobody opens beside it. Without this the note
                # becomes a pattern: "This file is an example..." compiles as a
                # valid regex, so it would load silently and sit in the count.
                logger.debug("Ignoring comment key %r in pattern file", pii_type)
                continue
            if not pattern or not isinstance(pattern, str):
                logger.warning("Skipping custom pattern '%s' with invalid regex", pii_type)
                continue

            try:
                re.compile(pattern)
                self.custom_pii_patterns[pii_type.strip()] = pattern
            except re.error as regex_error:
                logger.warning(
                    "Invalid custom regex for '%s': %s (%s)",
                    pii_type,
                    pattern,
                    regex_error,
                )

        if self.custom_pii_patterns:
            logger.info(
                "Loaded %d custom PII regex patterns",
                len(self.custom_pii_patterns),
            )

    def _load_custom_patterns_file(self, custom_patterns_path: str) -> None:
        """Load custom regex patterns from JSON file.

        Expected format:
        {
          "CUSTOM_ID": "regex_here",
          "ALT_DATE": "regex_here"
        }
        """
        try:
            with open(custom_patterns_path, "r", encoding="utf-8") as file_handle:
                data = json.load(file_handle)

            if not isinstance(data, dict):
                logger.warning(
                    "Custom pattern file must contain a JSON object: %s",
                    custom_patterns_path,
                )
                return

            self._add_custom_patterns(data)
            logger.info("Custom PII regex pattern file loaded: %s", custom_patterns_path)
        except Exception as error:
            logger.warning(
                "Failed to load custom PII regex pattern file %s: %s",
                custom_patterns_path,
                error,
            )

    # 9c: ``pii_patterns`` removed. It was a deprecated alias for
    # ``custom_pii_patterns``, kept -- as its own docstring said -- because
    # it was pre-existing public surface. That was a frozen-API argument,
    # and the freeze was lifted for this phase.

    def match_patterns(self, text: str) -> Optional[str]:
        """The regex step on its own: the first pattern that matches, or None.

        This *is* :meth:`detect_pii`'s regex step, given a name so the PDF
        review can ask "would a pattern flag this?" without the model (PDF
        pipeline, Phase 1b). The loop over :attr:`custom_pii_patterns` exists
        here and nowhere else -- a second copy would drift, and disagree only
        on the strings nobody tested.

        First match wins, in dict order, which is why the order in
        ``__init__`` matters: supplied patterns before the examples, and
        ``PATIENT_ID`` before ``MRN`` (#39). Case is ignored because OCR's case
        is unreliable. Blank text is None even if a pattern matches the empty
        string (``.*`` does) -- OCR emits empty boxes routinely.

        ⚠️ Nothing is caught. A non-string raises rather than reading as "no
        PII", and so does a pattern that fails at search time. ``detect_pii``
        still catches the latter (see its docstring); a caller of this method
        finds out.
        """
        if not text or not text.strip():
            return None
        # One dictionary since 6d -- the "built-in" / "custom" split was two
        # priorities around the model, not two kinds of thing.
        for pii_type, pattern in self.custom_pii_patterns.items():
            if re.search(pattern, text, re.IGNORECASE):
                return pii_type
        return None

    def detect_pii(self, text: str) -> Optional[str]:
        """GLiNER, then :meth:`match_patterns` for the PII GLiNER cannot capture.

        A GLiNER prediction wins and the patterns are not consulted. Otherwise
        -- no model, no prediction, or a GLiNER error -- the answer is
        :meth:`match_patterns`'s.

        ⚠️ Defect #40 (found 2026-10-05 by the PDF plan review; the operator
        decided 2026-10-06 to fix it in Phase 1b). The GLiNER call and the
        pattern loop used to share one ``try``, so when GLiNER raised, the
        ``except`` returned None and the patterns never ran: an MRN, SSN or
        date a pattern would have caught was reported as no PII. The DICOM
        pipeline shares this method, so that burned-in text stayed on the
        frame and the file reported success. GLiNER now has its own ``try``;
        its failure is logged at ERROR and the patterns run. Behaviour changes
        only after a GLiNER error, and only by adding detections. A malformed
        prediction (no ``"label"``) counts as a GLiNER failure for the same
        reason.

        ⚠️ Still fail-open, on purpose: an exception from
        :meth:`match_patterns` itself -- a pattern assigned straight into
        :attr:`custom_pii_patterns` that does not compile, say -- is logged at
        ERROR and returns None, as before 1b. #40 is the GLiNER path only
        (operator, 2026-10-06). Patterns loaded through ``__init__`` are
        compiled at load, so this needs a pattern that skipped that check.

        With ``torch_threads`` set on the detector, torch's thread count is
        set immediately before every ``predict_entities`` call (operator,
        2026-11-20). A full DICOM redact run measured 83.5% of its time in
        this call, all 1,402 calls on the one thread PaddleOCR leaves behind.

        GLiNER is asked for the detector's ``gliner_labels`` at its
        ``gliner_threshold`` (2026-12-01) -- by default :data:`GLINER_LABELS`
        at :data:`GLINER_THRESHOLD`, the call this made before they were
        settings.
        """
        if not text or not text.strip():
            return None

        if self.use_gliner and self.model:
            entities = list(self.gliner_labels)
            # Immediately before the call, every call: the DICOM pipeline
            # OCRs between calls and PaddleOCR leaves torch at one thread each
            # time (see set_torch_threads). A no-op with torch_threads=None.
            self._set_threads()
            try:
                predictions = self.model.predict_entities(
                    text, entities, threshold=self.gliner_threshold)
                if predictions:
                    return predictions[0]["label"]
            except Exception as e:
                # #40: fall through to the patterns rather than return None.
                logger.error(
                    "GLiNER failed during PII detection (%s: %s); falling back "
                    "to the regex patterns for this text",
                    type(e).__name__,
                    e,
                )

        try:
            return self.match_patterns(text)
        except Exception as e:
            logger.error("Error during PII detection: %s", e)
            return None

    # ── Every entity, every match (PDF pipeline, Phase 4a-2) ──
    def _pattern_spans(self, text: str) -> List[PiiSpan]:
        """Every non-empty match of every pattern: dict order, then text order.

        :meth:`match_patterns` asks whether any pattern matches; this asks
        where every match is. The two loops are tied by a test
        (``test_match_patterns_is_the_first_pattern_span``). Nothing is caught,
        as in :meth:`match_patterns`.
        """
        spans = []
        for pii_type, pattern in self.custom_pii_patterns.items():
            for match in re.finditer(pattern, text, re.IGNORECASE):
                if match.end() > match.start():
                    spans.append(PiiSpan(pii_type, match.start(), match.end(), "pattern", None))
        return spans

    def find_pii(self, text: str) -> PiiFindings:
        """Every GLiNER entity and every pattern match in *text*, with offsets.

        The PDF review's question (Phase 4a-2): not "is this PII?" but "where
        is all of it?". :meth:`detect_pii` is unchanged; for text within
        :data:`GLINER_MAX_WORDS` words with no zero-length pattern match,
        ``detect_pii(t)`` is the label of the first GLiNER span here if any,
        else of the first pattern span.

        * Longer text goes to GLiNER in overlapping chunks (see
          :data:`GLINER_CHUNK_WORDS`), counted with the model's own word
          splitter; offsets are mapped back to *text* and a span found in two
          chunks is reported once (same start, end and label).
        * When GLiNER fails -- it raises, or answers with something that is
          not a list of entities -- that is logged at ERROR with the
          exception's type only (its message could quote the text),
          ``gliner_error`` names the type, and the pattern spans are kept
          (#40's rule).
        * Blank text has no findings, whatever the patterns, and never
          reaches the model. A non-string raises ``TypeError``.
        """
        return self.find_pii_many([text])[0]

    def find_pii_many(self, texts: Sequence[str], *, batch_size: int = 16,
                      gliner_for: Optional[Callable[[str], bool]] = None) -> List[PiiFindings]:
        """:meth:`find_pii` for each of *texts*, in order, with GLiNER batched.

        Identical strings are checked once. Every GLiNER piece of every text
        goes to ``model.inference`` together, *batch_size* at a time. If that
        call fails, each text is tried again alone, so one text that breaks
        the model does not cost the others GLiNER.

        *gliner_for* (4b-1), when given, is asked once per distinct non-blank
        text whether GLiNER should read it -- the PDF image scan passes
        :func:`needs_gliner`. A text it rejects never reaches the model: its
        findings are the pattern spans, with ``chunks=0``,
        ``gliner_ran=False`` and no ``gliner_error`` (not asked is not
        failed). None, the default, sends every text.

        With ``torch_threads`` set on the detector, torch's thread count is
        set immediately before every ``model.inference`` call -- the
        one-at-a-time retry included -- and recorded on the findings.
        """
        if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
            raise ValueError(f"batch_size must be a whole number of at least 1, not {batch_size!r}")
        if gliner_for is not None and not callable(gliner_for):
            raise TypeError(f"gliner_for must be callable, not {type(gliner_for).__name__}")
        texts = list(texts)
        for text in texts:
            if not isinstance(text, str):
                raise TypeError(f"find_pii takes text, not {type(text).__name__}")
        unique = [t for t in dict.fromkeys(texts) if t.strip()]
        if not unique:
            return [NO_FINDINGS for _ in texts]
        # Per distinct text, after the dedupe: a repeat is the same key, so
        # it gets the same answer and cannot reach the model on its own.
        asked = unique if gliner_for is None else [t for t in unique if gliner_for(t)]

        gliner: Dict[str, Tuple[List[PiiSpan], Optional[str], int, Optional[int]]] = {}
        if asked and self.use_gliner and self.model:
            gliner = self._gliner_spans(asked, batch_size)

        found: Dict[str, PiiFindings] = {}
        for text in unique:
            spans, error, chunks, threads = gliner.get(text, ([], None, 0, None))
            found[text] = PiiFindings(
                spans=tuple(spans) + tuple(self._pattern_spans(text)),
                gliner_ran=chunks > 0 and error is None,
                gliner_error=error,
                chunks=chunks,
                torch_threads=threads,
            )
        return [found.get(text, NO_FINDINGS) for text in texts]

    def _set_threads(self) -> Optional[int]:
        """The count set for the GLiNER call about to be made, or None."""
        if self.torch_threads is None:
            return None
        if set_torch_threads(self.torch_threads) is None:
            return None                             # torch is not installed
        return self.torch_threads

    def _gliner_spans(self, texts: List[str], batch_size: int):
        """``{text: (spans, error type name or None, chunks, torch threads)}``."""
        pieces = {text: _gliner_chunks(self.model, text) for text in texts}
        try:
            return self._gliner_answer(pieces, batch_size)
        except Exception as first:  # noqa: BLE001 -- retried one text at a time
            if len(texts) == 1:
                failures = {texts[0]: type(first).__name__}
                out = {texts[0]: ([], type(first).__name__, len(pieces[texts[0]]), None)}
            else:
                out, failures = {}, {}
                for text in texts:
                    try:
                        out.update(self._gliner_answer({text: pieces[text]}, batch_size))
                    except Exception as exc:  # noqa: BLE001 -- recorded per text
                        failures[text] = type(exc).__name__
                        out[text] = ([], type(exc).__name__, len(pieces[text]), None)
            if failures:
                logger.error(
                    "GLiNER failed on %d of %d text(s) (%s); their findings are the "
                    "regex patterns' only",
                    len(failures), len(texts), ", ".join(sorted(set(failures.values()))),
                )
            return out

    def gliner_entities(self, texts: Sequence[str], *,
                        batch_size: int = 16) -> List[Tuple[PiiSpan, ...]]:
        """GLiNER's entities in each of *texts*: the DICOM header scan's call.

        ``header_gliner`` (2026-12-02; :mod:`deid_lab.processors.header_gliner`).
        GLiNER only -- no regex patterns -- asked for **this detector's**
        ``gliner_labels`` at its ``gliner_threshold``, the run's settings, as
        :meth:`detect_pii` is. Every chunk of every text goes to
        ``model.inference`` in **one call** (a file's values together); a
        text longer than GLiNER's window is chunked as :meth:`find_pii` does
        and the offsets are mapped back. Identical texts are sent once; blank
        ones are not sent and have no entities.

        ⚠️ **Raises** where :meth:`find_pii_many` falls back to patterns: a
        header value GLiNER did not read is not a value it found nothing in,
        and the caller fails the file. ``RuntimeError`` when GLiNER is not
        loaded; :class:`MalformedPrediction` for an answer that is not a list
        of entities; anything the model raises, as raised.
        """
        if not (self.use_gliner and self.model):
            raise RuntimeError("GLiNER is not loaded, so the header cannot be scanned")
        texts = list(texts)
        for text in texts:
            if not isinstance(text, str):
                raise TypeError(f"gliner_entities takes text, not {type(text).__name__}")
        unique = [t for t in dict.fromkeys(texts) if t.strip()]
        if not unique:
            return [() for _ in texts]
        pieces = {text: _gliner_chunks(self.model, text) for text in unique}
        answered = self._gliner_answer(pieces, batch_size, labels=self.gliner_labels,
                                       threshold=self.gliner_threshold)
        return [tuple(answered[t][0]) if t in answered else () for t in texts]

    def _gliner_answer(self, pieces: Dict[str, List[Tuple[int, str]]], batch_size: int,
                       *, labels: Optional[Sequence[str]] = None,
                       threshold: Optional[float] = None):
        flat = [piece for chunks in pieces.values() for _offset, piece in chunks]
        # Immediately before the call, every call: PaddleOCR resets torch to
        # one thread each time it runs (see set_torch_threads).
        threads = self._set_threads()
        # By default the module constants, never self.gliner_labels /
        # gliner_threshold: those are the DICOM pipeline's settings, and the
        # PDF review's labels and threshold do not change (operator,
        # 2026-12-01). Only gliner_entities -- the DICOM header scan -- passes
        # the detector's own.
        answers = self.model.inference(
            flat, list(GLINER_LABELS if labels is None else labels),
            threshold=GLINER_THRESHOLD if threshold is None else threshold,
            batch_size=batch_size)
        if not isinstance(answers, list) or len(answers) != len(flat):
            raise MalformedPrediction("one answer per text was expected")
        out, at = {}, 0
        for text, chunks in pieces.items():
            spans, seen = [], set()
            for offset, piece in chunks:
                for span in _checked_predictions(answers[at], piece):
                    moved = PiiSpan(span.label, span.start + offset, span.end + offset,
                                    span.source, span.score)
                    key = (moved.start, moved.end, moved.label)
                    if key not in seen:
                        seen.add(key)
                        spans.append(moved)
                at += 1
            out[text] = (spans, None, len(chunks), threads)
        return out


class PixelRedactor:
    """Redact or mark pixel data in images."""

    @staticmethod
    def detect_box_pii(box: TextBox, pii_detector: PIIDetector) -> Optional[str]:
        """Classify a box using its text and any alternative OCR readings.

        Union rule: the first reading that classifies as PII wins.  With a
        single reading this is identical to ``pii_detector.detect_pii(box.text)``,
        so standard-mode behaviour is unchanged.  With the several readings
        produced by enhanced small-text mode it recovers text that any one
        reading would have missed.
        """
        texts = [box.text]
        for candidate in (box.candidates or []):
            if candidate and candidate not in texts:
                texts.append(candidate)
        for text in texts:
            pii_type = pii_detector.detect_pii(text)
            if pii_type:
                return pii_type
        return None

    @staticmethod
    def redact_rectangles(
        image: np.ndarray, boxes: List[Tuple[int, int, int, int]], fill_value: int = 0
    ) -> np.ndarray:
        """Fill *boxes* with *fill_value*. Returns a copy.

        ⚠️ **The default of 0 is a raw pixel value, not a colour**, and it
        means opposite things on the two monochrome interpretations: black on
        MONOCHROME2, **white on MONOCHROME1**. It is also 0.0% of scale on a
        16-bit image whatever the interpretation.

        Resolve first --
        ``resolve_for(FillColor.BLACK, image, image_fill_context(dcm, image))``
        -- and pass the result. Every caller in this package does; the default
        exists because this signature is frozen API and predates the resolver.
        """
        image_copy = image.copy()
        for x, y, width, height in boxes:
            x1 = max(0, x)
            y1 = max(0, y)
            x2 = min(image_copy.shape[1], x + width)
            y2 = min(image_copy.shape[0], y + height)

            if len(image_copy.shape) == 3:
                image_copy[y1:y2, x1:x2, :] = fill_value
            else:
                image_copy[y1:y2, x1:x2] = fill_value

        return image_copy

    @staticmethod
    def _draw_outline(image: np.ndarray, x1, y1, x2, y2, value, thickness: int) -> None:
        """Draw a rectangle outline in-place using array slicing.

        Deliberately not ``cv2.rectangle``: slicing carries no depth
        restrictions, so the same code works on uint8, uint16, int16 and
        float without converting the array to something OpenCV prefers.
        Converting is what corrupted grayscale output in the first place.
        """
        border = max(1, int(thickness))
        # A thick border on a small box must not swallow it whole.
        border = min(border, max(1, (y2 - y1) // 2), max(1, (x2 - x1) // 2))

        image[y1:y1 + border, x1:x2] = value          # top
        image[y2 - border:y2, x1:x2] = value          # bottom
        image[y1:y2, x1:x1 + border] = value          # left
        image[y1:y2, x2 - border:x2] = value          # right

    @staticmethod
    def draw_boxes_on_pii(
        image: np.ndarray,
        text_boxes: List[TextBox],
        pii_detector: PIIDetector,
        thickness: int = 2,
        detect_all_text: bool = False,
        fill_context: Optional[dict] = None,
        scope: Optional[PixelScope] = None,
    ) -> Tuple[np.ndarray, List[TextBox]]:
        """Outline detected text instead of redacting it.

        The returned array has the **same dtype, shape and channel count** as
        *image*.  It previously did not: a 2-D input was converted to 3-channel
        BGR and rescaled to uint8 for OpenCV's benefit, which produced two
        distinct failures downstream (bugs #6 and #7).  On a single-frame
        grayscale file the 3-channel result was written to PixelData while
        SamplesPerPixel and PhotometricInterpretation stayed as they were,
        tripling the byte count and leaving a file pydicom reads back as three
        phantom frames.  On a multi-frame one, assigning ``(H, W, 3)`` into the
        ``(H, W)`` frame slot raised, a blanket ``except`` swallowed it, and
        the scan reported zero detections for every file while claiming
        success.

        Args:
            image: Input image array; neither dtype nor shape is changed.
            text_boxes: Detected text boxes.
            pii_detector: Used only for boxes not already classified.
            thickness: Outline thickness in pixels.
            detect_all_text: Draw every box rather than only the PII ones.
                Bug #12: scan mode drew PII-only regardless of this setting,
                so an all-text review was impossible.
            fill_context: Output of
                :func:`~deid_lab.redaction.fill.image_fill_context`.  Without
                it the array alone is used, which assumes MONOCHROME2.

        Returns:
            ``(marked_image, detected_pii_boxes)``.  The second element is
            always the PII subset, whatever was drawn -- the audit's
            ``detected_pii`` must not acquire non-PII entries just because
            *detect_all_text* widened the drawing.
        """
        marked_image = image.copy()

        # White, resolved for this image's photometric interpretation -- so
        # it is 0 on MONOCHROME1, where 0 *is* white.
        #
        # 9c removed a ``box_color`` parameter here. It was reachable from
        # tests and from nothing else: ``dicom.py`` is the only caller and
        # never passed it, and no CLI option or ``RunConfig`` field led to
        # it. An outline colour that no operator can choose is not a
        # setting. ``fill_color`` had the same shape in 1c591a7 and was
        # threaded through instead; the difference is that one had a
        # caller asking for it.
        outline = resolve_for(FillColor.WHITE, marked_image, fill_context)

        detected_pii: List[TextBox] = []

        # 7d-ii: `scope` is the newer spelling and wins when given. The two
        # say the same thing -- ALL_TEXT is detect_all_text=True -- so this is
        # a rename, and `detect_all_text` stays for callers that predate it.
        if scope is not None:
            detect_all_text = PixelScope(scope) is PixelScope.ALL_TEXT

        for box in text_boxes:
            pii_type = box.pii_type or PixelRedactor.detect_box_pii(box, pii_detector)
            if pii_type:
                box.pii_type = pii_type
                detected_pii.append(box)
            elif not detect_all_text:
                continue

            x1 = max(0, box.x)
            y1 = max(0, box.y)
            x2 = min(marked_image.shape[1], box.x + box.width)
            y2 = min(marked_image.shape[0], box.y + box.height)
            if x2 <= x1 or y2 <= y1:
                continue

            PixelRedactor._draw_outline(
                marked_image, x1, y1, x2, y2, outline, thickness
            )

            if pii_type:
                # The label is for human review; losing it must not lose the box.
                try:
                    cv2.putText(
                        marked_image,
                        str(pii_type),
                        (x1, max(y1 - 5, 15)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.4,
                        outline,
                        1,
                    )
                except Exception:
                    pass  # Ignore text rendering errors

        return marked_image, detected_pii

    @staticmethod
    def select_boxes(
        text_boxes: List[TextBox],
        scope: Optional[PixelScope] = None,
    ) -> List[TextBox]:
        """Which boxes the pixel action applies to. Phase 7d-ii.

        The one place that question is answered. It used to be answered in
        three, differently: ``draw_boxes_on_pii`` took a ``detect_all_text``
        argument, ``DetectionLog`` took another, and **redaction had none at
        all** -- :meth:`redact_preclassified` simply tested ``box.pii_type``
        inline, which is the whole reason "redact all text" did not exist as
        a behaviour. There was no parameter to pass.

        ``scope=None`` means :attr:`PixelScope.PII`, so a caller that has not
        been updated keeps the old, narrower selection.

        Boxes must already be classified -- see :meth:`classify_boxes`. An
        unclassified box has ``pii_type is None`` and is therefore invisible
        to ``PII`` scope, which is correct only if classification has run.
        """
        if scope is not None and PixelScope(scope) is PixelScope.ALL_TEXT:
            return list(text_boxes)
        return [box for box in text_boxes if box.pii_type]

    @staticmethod
    def classify_boxes(
        text_boxes: List[TextBox],
        pii_detector: PIIDetector,
    ) -> None:
        """Run PII detection on all text boxes and set their pii_type in-place.

        Call this once before using :meth:`redact_preclassified` to avoid
        redundant model inference when the same boxes are applied to
        multiple frames.
        """
        for box in text_boxes:
            if box.pii_type is None:
                box.pii_type = PixelRedactor.detect_box_pii(box, pii_detector)

    @staticmethod
    def redact_preclassified(
        image: np.ndarray,
        text_boxes: List[TextBox],
        fill_value: int = 0,
        scope: Optional[PixelScope] = None,
    ) -> List[Tuple[int, int, int, int]]:
        """Redact boxes whose pii_type is already set.  Modifies *image* in-place.

        This method does NOT call ``pii_detector.detect_pii`` and does NOT
        copy the image array.  The caller must ensure *image* is an owned
        (writable) array and that :meth:`classify_boxes` has been called on
        *text_boxes* beforehand.

        ⚠️ ``fill_value`` is a raw pixel value and its default of 0 means
        black on MONOCHROME2 and **white on MONOCHROME1** -- see
        :meth:`redact_rectangles`. ``DICOMProcessor`` resolves once per file
        and threads the result through every branch.

        Returns:
            List of ``(x, y, width, height)`` tuples for redacted regions.
        """
        redacted_boxes: List[Tuple[int, int, int, int]] = []

        # 7d-ii: the selection is a parameter. It used to be `if box.pii_type`
        # written here, which is why redacting all text was not a behaviour
        # the pipeline could be asked for -- there was nothing to ask.
        for box in PixelRedactor.select_boxes(text_boxes, scope):
            x1 = max(0, box.x)
            y1 = max(0, box.y)
            x2 = min(image.shape[1], box.x + box.width)
            y2 = min(image.shape[0], box.y + box.height)
            if x2 <= x1 or y2 <= y1:
                continue

            if len(image.shape) == 3:
                image[y1:y2, x1:x2, :] = fill_value
            else:
                image[y1:y2, x1:x2] = fill_value

            redacted_boxes.append((box.x, box.y, box.width, box.height))

        return redacted_boxes
