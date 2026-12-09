"""Every run records which commit of deid_lab produced it.

The secure environment installs the newest commit of the repository with
``pip install git+...`` each time it starts (operator, 2026-12-09), and the
version number has been ``0.1.0`` throughout, so nothing a run wrote said which
code wrote it. ``code_version`` finds the commit; the audit records, the job
record, the run banner, the PDF review's run record and ``deid-lab report``
carry it. Never the repository URL, which can carry a token.
"""
from __future__ import annotations

import json
import pathlib
import subprocess

import pytest
from click.testing import CliRunner

import deid_lab
from conftest import audit_records, job_records, make_dataset, write_dataset
from deid_lab import cli
from deid_lab import code_version as cv
from deid_lab.audit.logger import (UNRECORDED, AuditLogger, ReportGenerator,
                                   code_lines, summary_detail_lines)
from deid_lab.types import FileAuditLog

PACKAGE_DIR = pathlib.Path(deid_lab.__file__).resolve().parent
SHA = "0123456789abcdef0123456789abcdef01234567"
OTHER = "fedcba9876543210fedcba9876543210fedcba98"
#: Stands for a credential in an install URL. Deliberately not shaped like a
#: GitHub token: the publish audit refuses those prefixes anywhere in history.
TOKEN = "NOTAREALTOKEN0123"


@pytest.fixture(autouse=True)
def fresh_cache():
    real = cv._resolved             # a test may monkeypatch it away
    real.cache_clear()
    yield
    real.cache_clear()


def found(monkeypatch, commit=SHA, source="pip-vcs", modified=None):
    """Make the running code report *commit*, as if found by *source*."""
    monkeypatch.setattr(cv, "_resolved", lambda: (commit, source, modified))


# ── pip install git+... ─────────────────────────────────────────────────────
class FakeDist:
    def __init__(self, direct_url, base):
        self.direct_url, self.base = direct_url, pathlib.Path(base)

    def read_text(self, name):
        if name != "direct_url.json" or self.direct_url is None:
            return None
        return json.dumps(self.direct_url)

    def locate_file(self, path):
        return self.base / path


def installed(monkeypatch, direct_url, base=PACKAGE_DIR.parent):
    from importlib import metadata

    def distribution(name):
        assert name == cv.DISTRIBUTION
        return FakeDist(direct_url, base)

    monkeypatch.setattr(metadata, "distribution", distribution)


def vcs_url(commit=SHA, url=f"https://x-access-token:{TOKEN}@github.com/org/repo.git"):
    return {"url": url, "vcs_info": {"vcs": "git", "commit_id": commit,
                                     "requested_revision": "main"},
            "subdirectory": "deid_lab"}


class TestAPipInstallFromGit:
    def test_the_commit_pip_recorded_is_the_commit(self, monkeypatch):
        installed(monkeypatch, vcs_url())
        assert cv._from_pip() == (SHA, "pip-vcs", None)
        assert cv.code_version() == {"commit": SHA, "source": "pip-vcs", "modified": None}

    def test_an_install_that_is_not_the_imported_copy_is_not_used(self, monkeypatch,
                                                                  tmp_path):
        """A checkout first on sys.path shadows an install; the install's
        commit would describe code that is not running."""
        installed(monkeypatch, vcs_url(), base=tmp_path)
        assert cv._from_pip() is None

    @pytest.mark.parametrize("direct_url", [
        None,                                                 # an ordinary wheel
        {"url": "file:///src", "dir_info": {"editable": True}},   # pip install -e
        {"url": "https://h/x.tar.gz", "archive_info": {}},
        {"url": "u", "vcs_info": {"vcs": "hg", "commit_id": SHA}},
        {"url": "u", "vcs_info": {"vcs": "git", "commit_id": "main"}},
    ])
    def test_anything_else_is_not_a_recorded_commit(self, monkeypatch, direct_url):
        installed(monkeypatch, direct_url)
        assert cv._from_pip() is None

    def test_no_installed_distribution(self, monkeypatch):
        from importlib import metadata

        def missing(name):
            raise metadata.PackageNotFoundError(name)

        monkeypatch.setattr(metadata, "distribution", missing)
        assert cv._from_pip() is None


# ── a git checkout ──────────────────────────────────────────────────────────
def git(cwd, *args):
    return subprocess.run(["git", "-C", str(cwd), *args], check=True,
                          capture_output=True).stdout.decode().strip()


@pytest.fixture
def checkout(tmp_path):
    """A repository holding ``pkg/__init__.py``, committed."""
    repo = tmp_path / "repo"
    (repo / "pkg").mkdir(parents=True)
    git(repo, "init", "-q")
    git(repo, "config", "user.email", "t@example.invalid")
    git(repo, "config", "user.name", "t")
    git(repo, "config", "core.autocrlf", "false")
    (repo / "pkg" / "__init__.py").write_text("X = 1\n")
    (repo / "README").write_text("r\n")
    git(repo, "add", "-A")
    git(repo, "commit", "-qm", "one")
    return repo


class TestAGitCheckout:
    def test_head_is_the_commit(self, checkout):
        assert cv._from_git(checkout / "pkg") == (
            git(checkout, "rev-parse", "HEAD"), "git-checkout", False)

    def test_a_changed_package_file_is_modified(self, checkout):
        (checkout / "pkg" / "__init__.py").write_text("X = 2\n")
        assert cv._from_git(checkout / "pkg")[2] is True

    def test_changes_outside_the_package_are_not(self, checkout):
        (checkout / "README").write_text("changed\n")
        (checkout / "pkg" / "untracked.py").write_text("")
        assert cv._from_git(checkout / "pkg")[2] is False

    def test_a_package_inside_another_projects_repository_is_not_described(
            self, checkout):
        """A virtual environment inside some other repository: git answers,
        about that repository. Untracked here, so it is not this code."""
        venv_pkg = checkout / "venv" / "site-packages" / "deid_lab"
        venv_pkg.mkdir(parents=True)
        (venv_pkg / "__init__.py").write_text("")
        assert cv._from_git(venv_pkg) is None

    def test_outside_any_repository(self, tmp_path):
        (tmp_path / "pkg").mkdir()
        (tmp_path / "pkg" / "__init__.py").write_text("")
        assert cv._from_git(tmp_path / "pkg") is None

    def test_no_git_at_all(self, checkout, monkeypatch):
        def no_git(*a, **k):
            raise FileNotFoundError("git")

        monkeypatch.setattr(subprocess, "run", no_git)
        assert cv._from_git(checkout / "pkg") is None


# ── the answer ──────────────────────────────────────────────────────────────
class TestTheAnswer:
    def test_neither_is_unknown_and_not_an_error(self, monkeypatch):
        monkeypatch.setattr(cv, "_from_pip", lambda: None)
        monkeypatch.setattr(cv, "_from_git", lambda: None)
        assert cv.code_version() == {"commit": None, "source": "unknown", "modified": None}
        assert cv.describe() == "commit unknown"

    def test_pip_is_asked_first(self, monkeypatch):
        monkeypatch.setattr(cv, "_from_pip", lambda: (SHA, "pip-vcs", None))
        monkeypatch.setattr(cv, "_from_git", lambda: pytest.fail("git asked"))
        assert cv.code_version()["source"] == "pip-vcs"

    def test_worked_out_once_per_process(self, monkeypatch):
        calls = []
        monkeypatch.setattr(cv, "_from_pip", lambda: calls.append(1))
        monkeypatch.setattr(cv, "_from_git", lambda: (SHA, "git-checkout", False))
        cv.code_version(), cv.code_version()
        assert calls == [1]

    def test_a_fresh_dict_each_call(self):
        cv.code_version()["commit"] = "changed"
        assert cv.code_version()["commit"] != "changed"

    def test_the_running_code_is_found(self):
        """This suite runs from a checkout or a git install; either way the
        commit is a full SHA."""
        version = cv.code_version()
        assert version["source"] in cv.SOURCES
        if version["source"] != "unknown":
            assert cv._SHA.fullmatch(version["commit"])

    @pytest.mark.parametrize("version, text", [
        ({"commit": SHA, "modified": None}, "commit 0123456"),
        ({"commit": SHA, "modified": False}, "commit 0123456"),
        ({"commit": SHA, "modified": True}, "commit 0123456, modified"),
        ({"commit": None, "modified": None}, "commit unknown"),
    ])
    def test_describe(self, version, text):
        assert cv.describe(version) == text


# ── where it is recorded ────────────────────────────────────────────────────
def a_record(path="a.dcm", **kw):
    return FileAuditLog(file_path=path, file_type="dicom", input_hash="h",
                        success=True, **kw)


class TestTheAuditCarriesIt:
    def test_every_file_record(self, tmp_path, monkeypatch):
        found(monkeypatch)
        logger = AuditLogger(str(tmp_path))
        logger.log_file(a_record("a.dcm"))
        logger.log_file(a_record("b.dcm"))
        assert [r["deid_lab_commit"] for r in audit_records(tmp_path)] == [SHA, SHA]

    def test_unknown_is_null_not_absent(self, tmp_path, monkeypatch):
        found(monkeypatch, commit=None, source="unknown")
        AuditLogger(str(tmp_path)).log_file(a_record())
        record, = audit_records(tmp_path)
        assert "deid_lab_commit" in record and record["deid_lab_commit"] is None

    def test_the_job_record(self, tmp_path, monkeypatch):
        from datetime import datetime

        from deid_lab.types import JobMetadata

        found(monkeypatch, source="git-checkout", modified=True)
        logger = AuditLogger(str(tmp_path))
        logger.log_job(JobMetadata(job_id=logger.run_id, created_at=datetime.now(),
                                   recipe_path="r", input_dir="i", output_dir="o",
                                   status="completed"))
        job, = job_records(tmp_path)
        assert job["code_version"] == {"commit": SHA, "source": "git-checkout",
                                       "modified": True}

    def test_no_url_and_no_token_reaches_anything_written(self, tmp_path, monkeypatch):
        """The real resolution, from an install URL carrying a credential."""
        from datetime import datetime

        from deid_lab.types import JobMetadata

        installed(monkeypatch, vcs_url())
        logger = AuditLogger(str(tmp_path))
        logger.log_file(a_record())
        logger.log_job(JobMetadata(job_id=logger.run_id, created_at=datetime.now(),
                                   recipe_path="r", input_dir="i", output_dir="o",
                                   status="completed"))
        written = "".join(p.read_text(encoding="utf-8") for p in tmp_path.iterdir())
        assert SHA in written
        for leak in (TOKEN, "github.com", "x-access-token", "requested_revision"):
            assert leak not in written
        assert TOKEN not in json.dumps(cv.code_version()) + cv.describe()


class TestTheReportShowsIt:
    def write(self, audit_dir, commit, n, monkeypatch):
        found(monkeypatch, commit=commit)
        logger = AuditLogger(str(audit_dir))
        for i in range(n):
            logger.log_file(a_record(f"{commit}_{i}.dcm"))

    def test_one_commit_one_line(self, tmp_path, monkeypatch):
        self.write(tmp_path, SHA, 3, monkeypatch)
        summary = ReportGenerator(str(tmp_path)).generate_summary()
        assert summary["commits"] == {SHA: 3}
        assert code_lines(summary) == ["Code: commit 0123456 (3 files)"]
        assert summary_detail_lines(summary)[0] == "Code: commit 0123456 (3 files)"

    def test_mixed_code_is_listed_and_said(self, tmp_path, monkeypatch):
        self.write(tmp_path, SHA, 1, monkeypatch)
        self.write(tmp_path, OTHER, 2, monkeypatch)
        # A record from before the commit was recorded.
        old = next(tmp_path.glob("*audit.jsonl")).with_name("audit.jsonl")
        old.write_text(json.dumps({"file_path": "old.dcm", "success": True}) + "\n")
        summary = ReportGenerator(str(tmp_path)).generate_summary()
        assert summary["commits"] == {SHA: 1, OTHER: 2, UNRECORDED: 1}
        assert code_lines(summary) == [
            "Code: 3 commits -- these results come from different code",
            "  fedcba9     2 files",
            "  0123456     1 files",
            "  unrecorded  1 files",
        ]

    def test_an_old_directory_is_unrecorded(self, tmp_path):
        (tmp_path / "audit.jsonl").write_text(
            json.dumps({"file_path": "a.dcm", "success": True}) + "\n")
        summary = ReportGenerator(str(tmp_path)).generate_summary()
        assert code_lines(summary) == ["Code: commit unrecorded (1 files)"]

    def test_nothing_when_there_are_no_records(self, tmp_path):
        assert code_lines(ReportGenerator(str(tmp_path)).generate_summary()) == []

    def test_the_command_prints_it(self, tmp_path, monkeypatch):
        self.write(tmp_path, SHA, 2, monkeypatch)
        result = CliRunner().invoke(cli.cli, ["report", "--audit-dir", str(tmp_path),
                                              "--output", str(tmp_path / "r.csv")])
        assert result.exit_code == 0, result.output
        assert "Code: commit 0123456 (2 files)" in result.output


class TestARealRun:
    """End to end through ``deid-lab scan``: banner, audit and job agree."""

    def test_banner_audit_and_job(self, tmp_path, monkeypatch):
        found(monkeypatch, source="git-checkout", modified=False)
        recipe = tmp_path / "r.dicom"
        recipe.write_text("FORMAT dicom\n\n%header\n\nBLANK InstitutionName\n",
                          encoding="utf-8")
        source = tmp_path / "in"
        source.mkdir()
        write_dataset(make_dataset(rows=16, cols=16), source / "a.dcm")
        runner = CliRunner()
        with runner.isolated_filesystem(temp_dir=tmp_path):
            result = runner.invoke(cli.cli, [
                "scan", "--recipe", str(recipe), "--input", str(source), "--no-ocr",
                "--audit", str(tmp_path / "audit"), "--log-dir", str(tmp_path / "logs")])
        assert result.exit_code == 0, result.output
        assert result.output.splitlines()[0].startswith(
            f"DEID Lab v{deid_lab.__version__} (commit 0123456)  —  mode: scan")
        record, = audit_records(tmp_path / "audit")
        job, = job_records(tmp_path / "audit")
        assert record["deid_lab_commit"] == SHA
        assert job["code_version"]["commit"] == SHA


class TestThePdfReview:
    def test_the_run_record_carries_it(self, monkeypatch):
        from deid_lab.pdf import review_audit

        found(monkeypatch)
        assert review_audit.environment()["versions"]["deid_lab_commit"] == SHA

    def test_the_resume_fingerprint_does_not(self, monkeypatch):
        """A code update must not refuse to resume an unfinished review."""
        from deid_lab.pdf import config

        found(monkeypatch)
        before = config._result_versions()
        found(monkeypatch, commit=OTHER)
        assert "deid_lab_commit" not in before
        assert config._result_versions() == before
