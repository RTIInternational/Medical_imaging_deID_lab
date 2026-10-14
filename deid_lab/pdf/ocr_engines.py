"""OCR engines by detection limit: one per page size, not one per page.

PDF pipeline, Phase 3. PaddleOCR fixes ``det_limit_side_len`` when an engine
is built, and building one took 14-35 s on the development machine. Every
rendered page asks for its own limit -- its longest side + 32
(:attr:`deid_lab.pdf.render.PageImage.det_limit_side_len`) -- so the pipeline
needs engines for several limits without building one per page.

Measured in planning (Phase 3, ``probe2``): an engine whose limit is at least
the image's longest side gives **identical** boxes to one sized exactly; a
smaller limit shrinks the image first and gives different ones. So
:meth:`OcrEngineCache.for_limit` reuses the **smallest built engine whose limit
covers** the request -- never a smaller one -- and otherwise builds a new one
with the limit rounded **up** to a multiple of 32, so pages a few pixels apart
share an engine.

Each engine holds its own copy of the models; the memory each one costs is in
the 3-1 commit message. Phase 4b (``pdf/memory.py``) found detection memory
is held per engine and per input shape, ~0.62 GB per megapixel, so the PDF
pipeline now asks for one engine (``MemoryPolicy.engine_limit``) for every
page and puts every detection pass on one fixed canvas.

Not thread-safe: use one cache per worker thread (pdfium is not thread-safe
either, so a worker owns its document and its engines together).
"""
from __future__ import annotations

import logging
import numbers
import time
from typing import Callable, Dict, Tuple

from deid_lab.redaction.ocr_pii import OCREngine

__all__ = ["OcrEngineCache"]

logger = logging.getLogger(__name__)

#: New limits are rounded up to a multiple of this.
LIMIT_STEP = 32


class OcrEngineCache:
    """Builds :class:`OCREngine` s on demand, one per detection limit.

    Every engine is built with ``det_limit_side_len``, *drop_score* and
    *strict* -- the PDF pipeline keeps every reading (``drop_score=0``) and
    must tell a crash from a blank page (``strict``). *factory* builds an
    engine from those three keywords; it is ``OCREngine`` except in tests.
    """

    def __init__(self, *, drop_score: float = 0.0, strict: bool = True,
                 factory: Callable[..., OCREngine] = OCREngine):
        self._drop_score = drop_score
        self._strict = strict
        self._factory = factory
        self._engines: Dict[int, OCREngine] = {}
        self._start_seconds = 0.0

    def for_limit(self, det_limit_side_len: int) -> OCREngine:
        """An engine whose detection limit is at least *det_limit_side_len*.

        The smallest one already built that covers it, or a new one built at
        the limit rounded up to a multiple of 32. A failed build raises and
        caches nothing.
        """
        wanted = det_limit_side_len
        if (isinstance(wanted, bool) or not isinstance(wanted, numbers.Integral)
                or wanted <= 0):
            raise ValueError(f"det_limit_side_len must be a positive whole number, "
                             f"not {det_limit_side_len!r}")
        wanted = int(wanted)
        covering = [limit for limit in self._engines if limit >= wanted]
        if covering:
            return self._engines[min(covering)]
        limit = -(-wanted // LIMIT_STEP) * LIMIT_STEP
        started = time.perf_counter()
        engine = self._factory(det_limit_side_len=limit, drop_score=self._drop_score,
                               strict=self._strict)
        took = time.perf_counter() - started
        self._start_seconds += took
        self._engines[limit] = engine
        logger.info("Built an OCR engine for detection limit %d in %.1f s (%d built)",
                    limit, took, len(self._engines))
        return engine

    @property
    def limits(self) -> Tuple[int, ...]:
        """The detection limits built so far, smallest first."""
        return tuple(sorted(self._engines))

    @property
    def engines(self) -> Tuple[OCREngine, ...]:
        """The engines built so far, smallest limit first -- for
        :meth:`deid_lab.pdf.memory.MemoryPolicy.after_page` (4b-M)."""
        return tuple(self._engines[limit] for limit in sorted(self._engines))

    @property
    def engines_built(self) -> int:
        return len(self._engines)

    @property
    def start_seconds(self) -> float:
        """Seconds spent building engines, in total."""
        return self._start_seconds
