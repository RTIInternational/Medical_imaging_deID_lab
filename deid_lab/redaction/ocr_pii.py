"""Pixel redaction using PaddleOCR and GLiNER for PII detection."""
from __future__ import annotations

import logging
import os
import re
import sys
import traceback
import json
from dataclasses import dataclass

import cv2
import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class TextBox:
    """Detected text box with PII classification."""

    x: int
    y: int
    width: int
    height: int
    text: str
    pii_type: Optional[str] = None


class OCREngine:
    """Wrapper for PaddleOCR text detection."""

    def __init__(self, use_gpu: bool = False):
        """Initialize OCR engine (CPU-only by default)."""
        try:
            # Import torch first (if available) so its DLL paths are
            # configured before PaddleOCR/albumentations try to load it
            # indirectly.  Prevents WinError 127 on Windows.
            try:
                import torch  # noqa: F401
            except Exception:
                pass

            from paddleocr import PaddleOCR

            try:
                self.ocr = PaddleOCR(
                    use_angle_cls=True,
                    lang="en",
                    use_gpu=use_gpu,
                )
                logger.info("PaddleOCR initialized (GPU: %s)", use_gpu)
            except ValueError as e:
                if "use_gpu" in str(e):
                    self.ocr = PaddleOCR(use_angle_cls=True, lang="en")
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

    def extract_text_boxes(self, image: np.ndarray) -> List[TextBox]:
        """Extract text boxes from image using PaddleOCR."""
        if self.ocr is None:
            logger.warning("OCR not available, skipping text extraction")
            return []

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
                        points, (text, _confidence) = word_info
                        x_coords = [p[0] for p in points]
                        y_coords = [p[1] for p in points]

                        x = int(min(x_coords))
                        y = int(min(y_coords))
                        width = int(max(x_coords) - x)
                        height = int(max(y_coords) - y)

                        text_boxes.append(
                            TextBox(x=x, y=y, width=width, height=height, text=text)
                        )

            return text_boxes

        except Exception as e:
            logger.error("Error during OCR: %s", e)
            return []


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
    ):
        self.use_gliner = False
        self.model = None
        self._init_regex_patterns()
        self.custom_pii_patterns: Dict[str, str] = {}

        if custom_patterns:
            self._add_custom_patterns(custom_patterns)
        if custom_patterns_path:
            self._load_custom_patterns_file(custom_patterns_path)

        self._configure_windows_torch_dll_paths()

        logger.warning("GLiNER env: executable=%s", sys.executable)
        logger.warning("GLiNER env: cwd=%s", os.getcwd())
        logger.warning("GLiNER env: PYTHONHOME=%s", os.environ.get("PYTHONHOME"))
        logger.warning("GLiNER env: CONDA_PREFIX=%s", os.environ.get("CONDA_PREFIX"))
        path_value = os.environ.get("PATH", "")
        logger.warning("GLiNER env: PATH(head)=%s", path_value[:600])

        try:
            import torch

            logger.warning("GLiNER preflight: torch import OK (%s)", torch.__version__)
        except Exception as e:
            logger.warning(
                "GLiNER preflight: torch import failed (%s): %s",
                type(e).__name__,
                e,
            )

        try:
            from gliner import GLiNER

            logger.warning("GLiNER import OK. Loading model: %s", model_name)
            self.model = GLiNER.from_pretrained(model_name)
            self.use_gliner = True
            logger.warning("GLiNER initialized successfully: %s", model_name)
        except Exception as e:
            logger.warning(
                "GLiNER initialization failed (%s): %s",
                type(e).__name__,
                e,
            )
            logger.warning("Python: %s", sys.version)
            logger.warning("CWD: %s", os.getcwd())
            logger.warning("Traceback:\n%s", traceback.format_exc())

    def _add_custom_patterns(self, patterns: Dict[str, str]) -> None:
        """Validate and add custom regex patterns."""
        for pii_type, pattern in patterns.items():
            if not pii_type or not isinstance(pii_type, str):
                logger.warning("Skipping custom pattern with invalid pii_type: %s", pii_type)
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
            logger.warning(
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
            logger.warning("Custom PII regex pattern file loaded: %s", custom_patterns_path)
        except Exception as error:
            logger.warning(
                "Failed to load custom PII regex pattern file %s: %s",
                custom_patterns_path,
                error,
            )

    def _init_regex_patterns(self):
        self.pii_patterns = {
            "PHONE": r"\b(?:\+?1[-.]?)?\(?[0-9]{3}\)?[-.]?[0-9]{3}[-.]?[0-9]{4}\b",
            "SSN": r"\b(?!000|666|9\d{2})\d{3}[-.]?(?!00)\d{2}[-.]?(?!0000)\d{4}\b",
            "EMAIL": r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b",
            "ZIP": r"\b\d{5}(?:-\d{4})?\b",
            "DATE_OF_BIRTH": r"\b(?:19|20)\d{2}[-/]?(?:0[1-9]|1[0-2])[-/]?(?:0[1-9]|[12]\d|3[01])\b|\b(?:0[1-9]|1[0-2])[-/]?(?:0[1-9]|[12]\d|3[01])[-/]?(?:19|20)?\d{2}\b",
            "MRN": r"\b\d{6,10}\b",
            "PATIENT_ID": r"\bPT\d{6,8}\b|ID\s*:?\s*\d{6,10}\b",
        }

    def detect_pii(self, text: str) -> Optional[str]:
        if not text or not text.strip():
            return None

        try:
            for pii_type, pattern in self.custom_pii_patterns.items():
                if re.search(pattern, text, re.IGNORECASE):
                    return pii_type

            if self.use_gliner and self.model:
                entities = [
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
                ]
                predictions = self.model.predict_entities(text, entities, threshold=0.5)
                if predictions:
                    return predictions[0]["label"]

            for pii_type, pattern in self.pii_patterns.items():
                if re.search(pattern, text, re.IGNORECASE):
                    return pii_type

            return None
        except Exception as e:
            logger.error("Error during PII detection: %s", e)
            return None


class PixelRedactor:
    """Redact or mark pixel data in images."""

    @staticmethod
    def redact_rectangles(
        image: np.ndarray, boxes: List[Tuple[int, int, int, int]], fill_value: int = 0
    ) -> np.ndarray:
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
    def draw_boxes_on_pii(
        image: np.ndarray,
        text_boxes: List[TextBox],
        pii_detector: PIIDetector,
        box_color: Tuple[int, int, int] = (0, 0, 255),
        thickness: int = 2,
    ) -> Tuple[np.ndarray, List[TextBox]]:
        """Draw boxes around detected PII instead of redacting.
        
        Args:
            image: Input image array
            text_boxes: List of detected text boxes
            pii_detector: PII detector instance
            box_color: RGB color for box (default: red)
            thickness: Line thickness for box
            
        Returns:
            Tuple of (marked_image, detected_pii_boxes)
        """
        # Convert to RGB if grayscale for visualization
        if len(image.shape) == 2:
            marked_image = cv2.cvtColor(
                (image * 255 / image.max()).astype(np.uint8), cv2.COLOR_GRAY2BGR
            )
        else:
            marked_image = image.copy()
        
        # Ensure it's uint8 for cv2.rectangle
        if marked_image.dtype != np.uint8:
            marked_image = (marked_image * 255 / marked_image.max()).astype(np.uint8)
        
        detected_pii: List[TextBox] = []
        
        for box in text_boxes:
            pii_type = box.pii_type or pii_detector.detect_pii(box.text)
            if pii_type:
                box.pii_type = pii_type
                x1 = max(0, box.x)
                y1 = max(0, box.y)
                x2 = min(marked_image.shape[1], box.x + box.width)
                y2 = min(marked_image.shape[0], box.y + box.height)
                
                # Draw rectangle around PII
                cv2.rectangle(marked_image, (x1, y1), (x2, y2), box_color, thickness)
                
                # Draw label with PII type if space
                label = f"{pii_type}"
                try:
                    cv2.putText(
                        marked_image,
                        label,
                        (x1, max(y1 - 5, 15)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.4,
                        box_color,
                        1,
                    )
                except Exception:
                    pass  # Ignore text rendering errors
                
                detected_pii.append(box)
        
        return marked_image, detected_pii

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
                box.pii_type = pii_detector.detect_pii(box.text)

    @staticmethod
    def redact_preclassified(
        image: np.ndarray,
        text_boxes: List[TextBox],
        fill_value: int = 0,
    ) -> List[Tuple[int, int, int, int]]:
        """Redact boxes whose pii_type is already set.  Modifies *image* in-place.

        Unlike :meth:`redact_detected_pii`, this method does NOT call
        ``pii_detector.detect_pii`` and does NOT copy the image array.
        The caller must ensure *image* is an owned (writable) array and
        that ``classify_boxes`` has been called on *text_boxes* beforehand.

        Returns:
            List of ``(x, y, width, height)`` tuples for redacted regions.
        """
        redacted_boxes: List[Tuple[int, int, int, int]] = []

        for box in text_boxes:
            if box.pii_type:
                x1 = max(0, box.x)
                y1 = max(0, box.y)
                x2 = min(image.shape[1], box.x + box.width)
                y2 = min(image.shape[0], box.y + box.height)

                if len(image.shape) == 3:
                    image[y1:y2, x1:x2, :] = fill_value
                else:
                    image[y1:y2, x1:x2] = fill_value

                redacted_boxes.append((box.x, box.y, box.width, box.height))

        return redacted_boxes

    @staticmethod
    def redact_detected_pii(
        image: np.ndarray,
        text_boxes: List[TextBox],
        pii_detector: PIIDetector,
        fill_value: int = 0,
    ) -> Tuple[np.ndarray, List[Tuple[int, int, int, int]]]:
        redacted_image = image.copy()
        redacted_boxes: List[Tuple[int, int, int, int]] = []

        for box in text_boxes:
            pii_type = box.pii_type or pii_detector.detect_pii(box.text)
            if pii_type:
                box.pii_type = pii_type
                x1 = max(0, box.x)
                y1 = max(0, box.y)
                x2 = min(image.shape[1], box.x + box.width)
                y2 = min(image.shape[0], box.y + box.height)

                if len(redacted_image.shape) == 3:
                    redacted_image[y1:y2, x1:x2, :] = fill_value
                else:
                    redacted_image[y1:y2, x1:x2] = fill_value

                redacted_boxes.append((box.x, box.y, box.width, box.height))

        return redacted_image, redacted_boxes
