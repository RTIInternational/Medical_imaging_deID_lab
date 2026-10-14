"""PDF pipeline 3-1: ``OcrEngineCache`` -- one OCR engine per page size, not per page.

PaddleOCR fixes ``det_limit_side_len`` when the engine is built, and building
one takes 14-35 s here. Pages differ in size, so the pipeline needs engines for
several limits without building one per page. Measured in planning: an engine
whose limit is at least the image's longest side gives *identical* boxes to one
sized exactly, while a smaller limit shrinks the image and gives different
ones. So the cache may hand out a bigger engine than asked for, never a smaller
one, and it builds new limits rounded **up** to a multiple of 32 so pages a few
pixels apart share an engine.

No PaddleOCR here: a fake factory records what it was asked to build.
"""
from __future__ import annotations

import itertools

import pytest

from deid_lab.pdf import ocr_engines
from deid_lab.pdf.ocr_engines import OcrEngineCache
from deid_lab.redaction.ocr_pii import OCREngine


class FakeFactory:
    """Stands in for ``OCREngine``: records each build's keywords."""

    def __init__(self, raises=None):
        self.built: list = []
        self.raises = raises

    def __call__(self, **kwargs):
        if self.raises is not None:
            raise self.raises
        engine = type("FakeEngine", (), {})()
        engine.kwargs = dict(kwargs)
        self.built.append(engine)
        return engine

    @property
    def limits(self):
        return [e.kwargs["det_limit_side_len"] for e in self.built]


@pytest.fixture
def factory():
    return FakeFactory()


@pytest.fixture
def cache(factory):
    return OcrEngineCache(factory=factory)


class TestBuilding:
    def test_the_first_request_builds_one(self, cache, factory):
        engine = cache.for_limit(2232)
        assert factory.built == [engine]
        assert cache.engines_built == 1

    def test_what_the_factory_is_given(self, cache, factory):
        cache.for_limit(2232)
        assert factory.built[0].kwargs == {"det_limit_side_len": 2240,
                                           "drop_score": 0.0, "strict": True}

    def test_drop_score_and_strict_are_passed_through(self, factory):
        OcrEngineCache(drop_score=0.25, strict=False, factory=factory).for_limit(64)
        assert factory.built[0].kwargs == {"det_limit_side_len": 64,
                                           "drop_score": 0.25, "strict": False}

    @pytest.mark.parametrize("asked, built", [
        (1, 32), (32, 32), (33, 64), (1000, 1024), (1024, 1024), (1025, 1056),
        (1031, 1056), (1056, 1056), (2232, 2240), (2233, 2240), (2241, 2272),
    ])
    def test_new_limits_round_up_to_a_multiple_of_32(self, factory, asked, built):
        cache = OcrEngineCache(factory=factory)
        cache.for_limit(asked)
        assert factory.limits == [built]
        assert cache.limits == (built,)

    def test_rounding_never_gives_less_than_asked(self, factory):
        cache = OcrEngineCache(factory=factory)
        for asked in range(1, 400):
            cache.for_limit(asked)
        assert all(limit % 32 == 0 for limit in factory.limits)
        assert factory.limits == list(range(32, 448, 32))      # 32 .. 416

    def test_the_default_factory_is_the_ocr_engine(self):
        assert OcrEngineCache()._factory is OCREngine


class TestReuse:
    def test_the_same_limit_reuses_the_engine(self, cache, factory):
        first = cache.for_limit(2232)
        assert cache.for_limit(2232) is first
        assert cache.for_limit(2240) is first
        assert cache.engines_built == 1 and len(factory.built) == 1

    def test_a_bigger_engine_serves_a_smaller_page(self, cache, factory):
        big = cache.for_limit(4096)
        assert cache.for_limit(1056) is big
        assert factory.limits == [4096]

    def test_a_smaller_engine_never_serves_a_bigger_page(self, cache, factory):
        """A smaller limit would shrink the page before detection."""
        small = cache.for_limit(1056)
        big = cache.for_limit(2232)
        assert big is not small
        assert factory.limits == [1056, 2240]
        assert cache.for_limit(1057) is big

    def test_the_smallest_engine_that_covers_is_chosen(self, cache, factory):
        engines = {limit: cache.for_limit(limit) for limit in (1056, 2240, 4096)}
        assert factory.limits == [1056, 2240, 4096]
        assert cache.for_limit(1000) is engines[1056]
        assert cache.for_limit(1100) is engines[2240]
        assert cache.for_limit(2241) is engines[4096]
        assert cache.engines_built == 3
        assert cache.limits == (1056, 2240, 4096)

    def test_once_a_big_engine_exists_nothing_smaller_is_built(self, cache, factory):
        cache.for_limit(4096)
        for limit in (1056, 2240, 3000, 4096):
            cache.for_limit(limit)
        assert factory.limits == [4096]


class TestBookkeeping:
    def test_start_seconds_adds_up_the_builds(self, factory, monkeypatch):
        ticks = itertools.count(start=0.0, step=1.5)
        monkeypatch.setattr(ocr_engines.time, "perf_counter", lambda: next(ticks))
        cache = OcrEngineCache(factory=factory)
        assert cache.start_seconds == 0.0
        cache.for_limit(100)
        cache.for_limit(100)              # reused: no time
        cache.for_limit(2000)
        assert cache.start_seconds == pytest.approx(3.0)

    def test_nothing_built_yet(self, cache):
        assert cache.limits == () and cache.engines_built == 0
        assert cache.engines == ()

    def test_the_engines_smallest_limit_first(self, cache):
        """4b-M: ``MemoryPolicy.after_page`` clears every engine built."""
        engines = [cache.for_limit(limit) for limit in (1056, 2240, 4096)]
        cache.for_limit(2000)                          # reused: nothing new
        assert cache.engines == tuple(engines)
        assert len(set(map(id, engines))) == 3

    def test_a_failed_build_caches_nothing(self):
        boom = RuntimeError("no paddle")
        factory = FakeFactory(raises=boom)
        cache = OcrEngineCache(factory=factory)
        with pytest.raises(RuntimeError) as info:
            cache.for_limit(1056)
        assert info.value is boom
        assert cache.limits == () and cache.engines_built == 0
        factory.raises = None
        cache.for_limit(1056)
        assert cache.engines_built == 1


class TestValidation:
    @pytest.mark.parametrize("bad", [0, -32, True, False, 1.5, 1056.0, "1056", None])
    def test_a_bad_limit_is_refused(self, cache, factory, bad):
        with pytest.raises(ValueError, match="det_limit_side_len"):
            cache.for_limit(bad)
        assert factory.built == []

    def test_a_numpy_integer_is_accepted(self, cache, factory):
        import numpy as np

        cache.for_limit(np.int64(1000))
        assert factory.limits == [1024]
        assert type(cache.limits[0]) is int
