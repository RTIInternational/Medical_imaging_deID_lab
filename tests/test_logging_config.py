"""configure_logging owns levels, handlers, and third-party noise.

The point of the function is that a surface asks for a level instead of
reaching into handlers. Both surfaces were reaching: the CLI built a handler
by hand and called a separate helper that knew the names of four
dependencies, and the notebook carried eighteen lines doing the same.

These tests restore whatever global logging state they touch, since the
module under test mutates the process-wide logging configuration.
"""
from __future__ import annotations

import logging

import pytest

from deid_lab.logging_config import (
    LIBRARY_LOGGER,
    NOISY_THIRD_PARTY,
    configure_logging,
    level_for_verbosity,
)


@pytest.fixture(autouse=True)
def restore_logging():
    """Snapshot and restore the loggers this module reconfigures."""
    names = [LIBRARY_LOGGER, *NOISY_THIRD_PARTY]
    saved = {
        name: (
            logging.getLogger(name).level,
            list(logging.getLogger(name).handlers),
            logging.getLogger(name).propagate,
        )
        for name in names
    }
    yield
    for name, (level, handlers, propagate) in saved.items():
        target = logging.getLogger(name)
        # Close handlers the test added before dropping them. On Windows an
        # open FileHandler keeps its log file locked, so simply reassigning
        # the list would leave tmp_path undeletable.
        for handler in list(target.handlers):
            if handler not in handlers:
                try:
                    handler.close()
                except Exception:
                    pass
        target.setLevel(level)
        target.handlers = handlers
        target.propagate = propagate


class TestVerbosityMapping:
    @pytest.mark.parametrize("verbosity,expected", [
        (0, logging.WARNING),
        (1, logging.INFO),
        (2, logging.DEBUG),
        (3, logging.DEBUG),
        (99, logging.DEBUG),
        (-1, logging.WARNING),
    ])
    def test_counts_map_to_levels_and_clamp(self, verbosity, expected):
        assert level_for_verbosity(verbosity) == expected

    def test_the_console_handler_gets_that_level(self):
        library = configure_logging(verbosity=1)

        streams = [
            h for h in library.handlers
            if isinstance(h, logging.StreamHandler)
            and not isinstance(h, logging.FileHandler)
        ]
        assert len(streams) == 1
        assert streams[0].level == logging.INFO


class TestHandlersAreReplacedNotStacked:
    def test_repeated_calls_do_not_duplicate_handlers(self):
        """A notebook cell gets re-run; output must not double."""
        first = configure_logging()
        count = len(first.handlers)

        for _ in range(4):
            configure_logging()

        assert len(logging.getLogger(LIBRARY_LOGGER).handlers) == count

    def test_a_log_file_receives_debug_even_with_a_quiet_console(self, tmp_path):
        """The usual pairing: quiet console, complete file."""
        log_file = tmp_path / "run.log"

        library = configure_logging(verbosity=0, log_file=str(log_file))
        logging.getLogger("deid_lab.somewhere").debug("internal detail %d", 7)

        for handler in library.handlers:
            handler.flush()
        text = log_file.read_text(encoding="utf-8")
        assert "internal detail 7" in text, "DEBUG reached the file"

        console = [
            h for h in library.handlers
            if isinstance(h, logging.StreamHandler)
            and not isinstance(h, logging.FileHandler)
        ]
        assert console[0].level == logging.WARNING, "but not the console"

    def test_console_false_gives_a_file_only_run(self, tmp_path):
        library = configure_logging(log_file=str(tmp_path / "x.log"), console=False)

        assert not any(
            isinstance(h, logging.StreamHandler)
            and not isinstance(h, logging.FileHandler)
            for h in library.handlers
        )

    def test_no_handlers_at_all_still_leaves_a_null_handler(self):
        """Never fall back to Python's last-resort stderr handler."""
        library = configure_logging(console=False)

        assert library.handlers
        assert all(isinstance(h, logging.NullHandler) for h in library.handlers)

    def test_propagation_is_off_by_default(self):
        assert configure_logging().propagate is False

    def test_propagation_can_be_requested(self):
        assert configure_logging(propagate=True).propagate is True


class TestThirdPartyQuieting:
    """The twelve notebook lines this replaces."""

    def test_every_noisy_logger_is_held_down(self):
        configure_logging()

        for name, expected in NOISY_THIRD_PARTY.items():
            third_party = logging.getLogger(name)
            assert third_party.level == expected, name
            assert third_party.propagate is False, name

    def test_paddle_and_pydicom_are_covered(self):
        """Named explicitly: these are the ones the notebook silenced by hand."""
        assert {"ppocr", "paddle", "paddleocr", "pydicom"} <= set(NOISY_THIRD_PARTY)

    def test_it_can_be_declined(self):
        pydicom_logger = logging.getLogger("pydicom")
        pydicom_logger.setLevel(logging.NOTSET)
        pydicom_logger.propagate = True

        configure_logging(quiet_third_party=False)

        assert pydicom_logger.level == logging.NOTSET, "left alone"
        assert pydicom_logger.propagate is True


class TestLevelsCarryMeaning:
    """WARNING means the run protected less than asked; not "interesting"."""

    def test_progress_messages_are_no_longer_warnings(self):
        """The nine "checkmark" lines and seven "OCR debug" ones were warnings."""
        import re
        from pathlib import Path

        root = Path(__file__).parent.parent / "deid_lab"
        offenders = []
        for path in root.rglob("*.py"):
            for lineno, line in enumerate(
                path.read_text(encoding="utf-8").splitlines(), start=1
            ):
                if "logger.warning" not in line:
                    continue
                if re.search(r'logger\.warning\(\s*f?"?✓', line):
                    offenders.append(f"{path.name}:{lineno} checkmark progress")
                if re.search(r'logger\.warning\(\s*$', line):
                    continue
                if '"OCR debug' in line or '"OCR box' in line:
                    offenders.append(f"{path.name}:{lineno} OCR detail")

        assert not offenders, "these belong at info/debug:\n  " + "\n  ".join(offenders)

    def test_the_environment_dump_is_debug(self):
        """Five lines printed the interpreter's PATH on every construction."""
        from pathlib import Path

        source = (
            Path(__file__).parent.parent / "deid_lab" / "redaction" / "ocr_pii.py"
        ).read_text(encoding="utf-8")

        for line in source.splitlines():
            if "GLiNER env:" in line:
                assert "logger.debug" in line, line.strip()
