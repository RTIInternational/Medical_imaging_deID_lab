"""The ``models`` marker is opt-in: real-model tests are skipped by default."""
from __future__ import annotations

import pytest

from model_tests import ENV_VAR, models_enabled, skip_model_tests


class _Item:
    def __init__(self, marked: bool):
        self.marked = marked
        self.added = []

    def get_closest_marker(self, name):
        return object() if (self.marked and name == "models") else None

    def add_marker(self, marker):
        self.added.append(marker)


@pytest.mark.parametrize("value, expected", [
    (None, False), ("", False), ("0", False), ("true", False), ("yes", False),
    ("1", True), (" 1 ", True),
])
def test_only_exactly_one_turns_them_on(value, expected):
    environ = {} if value is None else {ENV_VAR: value}
    assert models_enabled(environ) is expected


def test_marked_tests_are_skipped_by_default():
    items = [_Item(True), _Item(False), _Item(True)]
    assert skip_model_tests(items, {}) == 2
    assert [len(i.added) for i in items] == [1, 0, 1]
    assert all(m.name == "skip" for i in items for m in i.added)


def test_marked_tests_run_when_enabled():
    items = [_Item(True), _Item(False)]
    assert skip_model_tests(items, {ENV_VAR: "1"}) == 0
    assert all(not i.added for i in items)


def test_the_marker_is_registered(pytestconfig):
    lines = pytestconfig.getini("markers")
    assert any(line.startswith("models:") for line in lines)


_ran = []


@pytest.mark.models
def test_a_marked_test():
    _ran.append(True)


def test_conftest_skips_the_marked_test_unless_enabled():
    """Runs after the marked test above (definition order): the hook is wired."""
    import os

    assert bool(_ran) is models_enabled(os.environ)
