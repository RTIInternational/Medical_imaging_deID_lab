"""The ``models`` marker: tests that load real PaddleOCR or GLiNER.

The default suite never loads a model (``StubOCR`` and ``StubPII`` stand in),
so it runs in minutes and the same everywhere. Some PDF-pipeline checks only
mean something against the real models -- orientation read by real OCR, a
planted name found by real GLiNER -- and take minutes each. They are marked
``@pytest.mark.models`` and run only when ``DEID_MODEL_TESTS=1`` is set, at
each commit's exit.
"""
from __future__ import annotations

from typing import Iterable, Mapping

import pytest

#: The environment variable that turns the ``models`` tests on.
ENV_VAR = "DEID_MODEL_TESTS"

_REASON = f"loads a real model; set {ENV_VAR}=1 to run"


def models_enabled(environ: Mapping[str, str]) -> bool:
    """True only when the variable is exactly ``1``."""
    return environ.get(ENV_VAR, "").strip() == "1"


def skip_model_tests(items: Iterable[pytest.Item], environ: Mapping[str, str]) -> int:
    """Add a skip to every ``models`` test unless enabled; return how many."""
    if models_enabled(environ):
        return 0
    skipped = 0
    marker = pytest.mark.skip(reason=_REASON)
    for item in items:
        if item.get_closest_marker("models") is not None:
            item.add_marker(marker)
            skipped += 1
    return skipped
