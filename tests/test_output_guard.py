"""Phase 7f -- the output boundary.

The guard this replaces shipped in 6a and 6b and was defeated by any relative
path (defect #25). Most of what is below is that case, spelled several ways,
because the failure was silent: the tool wrote renders of a patient banner
inside the checkout and said nothing.

Every test builds its own repository out of a ``.git`` entry in a tmp_path.
Nothing here runs git, for the same reason the implementation does not.
"""
from __future__ import annotations

import os
from pathlib import Path

import pytest

from deid_lab.utils.output_guard import (
    OutputInsideRepositoryError,
    find_enclosing_repo,
    refuse_if_in_git_repo,
)


@pytest.fixture
def repo(tmp_path):
    """A working tree at ``tmp_path/repo`` with a package subdirectory.

    Shaped like this project: the checkout root is *above* the directory the
    code lives in, so a walk that stops early finds nothing.
    """
    root = tmp_path / "repo"
    (root / ".git").mkdir(parents=True)
    (root / "pkg" / "tools").mkdir(parents=True)
    return root


@pytest.fixture
def outside(tmp_path):
    d = tmp_path / "elsewhere"
    d.mkdir()
    return d


# ───────────────────────────────────────────────────────────────────────────
# find_enclosing_repo
# ───────────────────────────────────────────────────────────────────────────
class TestFindEnclosingRepo:
    def test_the_root_itself(self, repo):
        assert find_enclosing_repo(repo) == repo

    def test_a_subdirectory(self, repo):
        assert find_enclosing_repo(repo / "pkg" / "tools") == repo

    def test_a_path_that_does_not_exist_yet(self, repo):
        """An output directory is named before it is created."""
        assert find_enclosing_repo(repo / "pkg" / "out" / "renders") == repo

    def test_outside_is_none(self, outside):
        assert find_enclosing_repo(outside) is None

    def test_a_git_file_counts(self, tmp_path):
        """A linked worktree's ``.git`` is a file, not a directory.

        ``is_dir()`` here would let every worktree through.
        """
        root = tmp_path / "wt"
        root.mkdir()
        (root / ".git").write_text("gitdir: /elsewhere/.git/worktrees/wt\n")
        assert find_enclosing_repo(root / "sub" / "out") == root

    def test_the_nearest_repo_wins(self, tmp_path):
        outer = tmp_path / "outer"
        (outer / ".git").mkdir(parents=True)
        inner = outer / "inner"
        (inner / ".git").mkdir(parents=True)
        assert find_enclosing_repo(inner / "out") == inner

    @pytest.mark.parametrize("spec", ["out", "./renders", "../out", "sub/../out"])
    def test_it_resolves_relative_paths_itself(self, repo, monkeypatch, spec):
        """#25 again, one layer down -- and this is where it was missed.

        ``refuse_if_in_git_repo`` resolves before calling this, so the first
        pass of these tests stayed green with the defect restored *here*. A
        mutation caught it. This function is public and is the one a caller
        reaching for "am I inside a repo" will use directly, so it has to be
        correct on its own rather than because its only caller is careful.
        """
        monkeypatch.chdir(repo / "pkg" / "tools")
        assert find_enclosing_repo(spec) == repo

    def test_an_unresolvable_path_is_still_walked(self, repo, monkeypatch):
        """"Cannot tell" must not read as "safe".

        The fallback is unreachable through any input I can write, so it is
        reached by breaking ``resolve``. Without the fallback this returns
        ``None`` for a path inside a repository -- which is the answer that
        lets the write through.
        """
        monkeypatch.chdir(repo / "pkg" / "tools")

        def explode(self, *a, **k):
            raise OSError("resolve is unavailable")

        monkeypatch.setattr(Path, "resolve", explode)
        assert find_enclosing_repo("out") == repo


# ───────────────────────────────────────────────────────────────────────────
# Defect #25 -- the relative-path hole
# ───────────────────────────────────────────────────────────────────────────
class TestRelativePathsAreResolvedFirst:
    """The bug the two shipped copies had.

    ``Path("out").parents`` is ``[Path(".")]``, so the old walk tested
    ``out/.git`` and ``./.git`` and stopped. From a subdirectory of a
    repository neither exists, and the guard passed.
    """

    @pytest.mark.parametrize("spec", [
        "out",
        "./renders",
        "../out",
        "sub/../out",
        "./a/b/../../out",
    ])
    def test_a_relative_path_from_inside_a_repo_is_caught(
            self, repo, monkeypatch, spec):
        monkeypatch.chdir(repo / "pkg" / "tools")
        with pytest.raises(OutputInsideRepositoryError):
            refuse_if_in_git_repo(spec)

    def test_the_old_walk_would_have_missed_every_one_of_them(self, repo,
                                                              monkeypatch):
        """Pins the defect, so a revert cannot pass quietly.

        This is the pre-fix implementation verbatim. If it ever starts
        catching these, the cases above have stopped being a regression test
        and need rewriting rather than deleting.
        """
        monkeypatch.chdir(repo / "pkg" / "tools")

        def old_guard(path: Path) -> bool:
            return any((parent / ".git").exists()
                       for parent in [path, *path.parents])

        for spec in ("out", "./renders", "../out"):
            assert not old_guard(Path(spec)), spec
            with pytest.raises(OutputInsideRepositoryError):
                refuse_if_in_git_repo(spec)

    def test_a_relative_path_outside_a_repo_is_allowed(self, outside,
                                                       monkeypatch):
        monkeypatch.chdir(outside)
        assert refuse_if_in_git_repo("out") == (outside / "out").resolve()

    def test_dot_dot_out_of_the_repo_is_allowed(self, repo, outside,
                                                monkeypatch):
        """Resolution must not be so eager that it refuses a legitimate path."""
        monkeypatch.chdir(repo / "pkg")
        escaped = os.path.relpath(outside / "out", repo / "pkg")
        assert refuse_if_in_git_repo(escaped) == (outside / "out").resolve()


# ───────────────────────────────────────────────────────────────────────────
# refuse_if_in_git_repo
# ───────────────────────────────────────────────────────────────────────────
class TestRefuse:
    def test_an_absolute_path_inside_is_refused(self, repo):
        with pytest.raises(OutputInsideRepositoryError):
            refuse_if_in_git_repo(repo / "pkg" / "out")

    def test_outside_returns_the_resolved_path(self, outside):
        assert refuse_if_in_git_repo(outside / "out") == (outside / "out").resolve()

    def test_it_accepts_a_string(self, outside):
        assert refuse_if_in_git_repo(str(outside / "out")).name == "out"

    def test_the_message_names_the_repository_and_both_paths(self, repo,
                                                             monkeypatch):
        """The root is not obvious -- here, as in this project, it is a level up."""
        monkeypatch.chdir(repo / "pkg" / "tools")
        with pytest.raises(OutputInsideRepositoryError) as exc:
            refuse_if_in_git_repo("out", what="triage output")
        message = str(exc.value)
        assert "triage output" in message
        # Not `str(repo) in message`: the resolved output path starts with the
        # repository root, so that assertion passes even when the root line is
        # gone. A mutation dropping it survived the first version of this test.
        assert f"repository {repo}" in message
        assert f"resolves to {(repo / 'pkg' / 'tools' / 'out').resolve()}" in message

    def test_what_defaults_to_output(self, repo):
        with pytest.raises(OutputInsideRepositoryError, match="write output inside"):
            refuse_if_in_git_repo(repo / "out")

    def test_nothing_is_created(self, outside):
        """A check must not have a side effect; the caller makes the directory."""
        target = outside / "out"
        refuse_if_in_git_repo(target)
        assert not target.exists()


# ───────────────────────────────────────────────────────────────────────────
# The two tools use it
# ───────────────────────────────────────────────────────────────────────────
class TestBothToolsAreWiredToIt:
    """They each carried their own copy, and only one had the full message.

    A second copy of a security check is a second thing to get wrong; these
    two had already drifted apart in wording before they drifted in behaviour.
    """

    @pytest.mark.parametrize("name", ["inspect_batch.py", "check_box_rules.py"])
    def test_the_tool_imports_the_shared_guard(self, name):
        source = (Path(__file__).resolve().parents[1] / "tools" / name).read_text(
            encoding="utf-8")
        assert "from deid_lab.utils.output_guard import" in source, (
            f"{name} must use the shared guard"
        )
        assert "for parent in [path, *path.parents]" not in source, (
            f"{name} still carries its own copy"
        )
