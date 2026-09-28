"""Phase 9a -- the gate has to be able to fail.

Before this, ``ci.yml``'s pytest step carried ``continue-on-error: true`` with
the comment "Remove this when tests are added".  There were 1780.  Every other
step carried it too, so **no step in that workflow could fail a build** -- and
the workflow could not run in the first place, because GitHub reads
``.github/`` only at the repository root and the private root is one level
above the package.

So these tests assert three things that a green suite cannot:

* the step that runs pytest is not exempted from failing;
* any step that *is* exempted says so in its name, because an advisory check
  nobody has written down as advisory reads as a gate;
* the interpreter range in ``pyproject.toml`` matches the one CI actually
  exercises -- ``requires-python`` claimed ``>=3.9`` for months against a
  dependency set that cannot install below 3.10, and no CI run could have
  contradicted it.

⚠️ Two workflows, and they are not interchangeable.  ``PKG_ROOT/.github/`` is
the copy that lands at the root of the **public** repo after
``--subdirectory-filter deid_lab``.  ``PKG_ROOT.parent/.github/`` is the
**private** repo's own, and it does not exist in a public checkout -- so the
tests for it skip rather than fail, and one test pins that the skip is about
absence and not about a typo in the path.
"""

from __future__ import annotations

import pathlib
import re

import pytest

yaml = pytest.importorskip("yaml", reason="pyyaml is declared in the dev extra")

# The directory holding pyproject.toml: ``deid_lab/`` in the private repo,
# the root itself in the public one.
PKG_ROOT = pathlib.Path(__file__).resolve().parents[1]

PUBLIC_WORKFLOW = PKG_ROOT / ".github" / "workflows" / "ci.yml"
PRIVATE_WORKFLOW = PKG_ROOT.parent / ".github" / "workflows" / "ci.yml"

PYPROJECT = PKG_ROOT / "pyproject.toml"

#: The interpreters 9a measured as installable. Floor: pydicom>=3.0.2 resolves
#: to exactly 3.0.2, which requires >=3.10. Ceiling: numpy<2.0 caps at 1.26.4,
#: whose newest wheel tag is cp312.
SUPPORTED = ("3.10", "3.11", "3.12")


def load(path: pathlib.Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def steps_of(workflow: dict) -> list[dict]:
    """Every step of every job, flattened."""
    out: list[dict] = []
    for job in workflow["jobs"].values():
        out.extend(job.get("steps") or [])
    return out


def pytest_steps(workflow: dict) -> list[dict]:
    """Steps whose ``run`` invokes pytest.

    ⚠️ Matches the word, not a substring: ``pytest-cov`` in a pip install
    line is not a step that runs tests.
    """
    return [
        s
        for s in steps_of(workflow)
        if isinstance(s.get("run"), str) and re.search(r"(^|\s)pytest(\s|$)", s["run"])
    ]


def python_versions(workflow: dict) -> set[str]:
    """Every interpreter the workflow names, from matrices and from setup-python."""
    found: set[str] = set()
    for job in workflow["jobs"].values():
        matrix = (job.get("strategy") or {}).get("matrix") or {}
        for key in ("python", "python-version"):
            found.update(str(v) for v in matrix.get(key, []))
            for entry in matrix.get("include", []):
                if key in entry:
                    found.add(str(entry[key]))
        for step in job.get("steps") or []:
            spec = (step.get("with") or {}).get("python-version")
            if isinstance(spec, str) and not spec.startswith("${{"):
                found.add(spec)
    return found


# --------------------------------------------------------------------------
# The gate
# --------------------------------------------------------------------------
class TestThePytestStepCanFail:
    """The whole point of 9a, asserted on both workflows."""

    def test_the_public_workflow_exists(self):
        assert PUBLIC_WORKFLOW.is_file(), f"missing: {PUBLIC_WORKFLOW}"

    def test_a_pytest_step_was_actually_found(self):
        """Otherwise "no gated pytest step" is true of a workflow with none.

        This is the guard on the guard: a rename of the step, or a change to
        how the suite is invoked, must not turn the check below into a
        vacuous pass.
        """
        assert pytest_steps(load(PUBLIC_WORKFLOW)), "no step runs pytest"

    def test_the_public_pytest_step_is_not_exempted(self):
        for step in pytest_steps(load(PUBLIC_WORKFLOW)):
            assert not step.get("continue-on-error"), (
                f"{step.get('name', '(unnamed)')!r} runs the suite and cannot "
                "fail the build"
            )

    @pytest.mark.skipif(
        not PRIVATE_WORKFLOW.is_file(),
        reason="public checkout: the private repo's root workflow is not here",
    )
    def test_the_private_pytest_step_is_not_exempted(self):
        found = pytest_steps(load(PRIVATE_WORKFLOW))
        assert found, "no step runs pytest"
        for step in found:
            assert not step.get("continue-on-error"), (
                f"{step.get('name', '(unnamed)')!r} runs the suite and cannot "
                "fail the build"
            )


class TestAnAdvisoryStepSaysSo:
    """A check that cannot fail is only honest if it is labelled."""

    def test_every_exempted_step_is_named_advisory(self):
        for step in steps_of(load(PUBLIC_WORKFLOW)):
            if step.get("continue-on-error"):
                name = step.get("name", "")
                assert "advisory" in name.lower(), (
                    f"{name!r} carries continue-on-error but does not say it "
                    "is advisory"
                )

    def test_the_old_comment_is_gone(self):
        """The literal line that sat over 1780 tests for eight phases."""
        assert "Remove this when tests are added" not in PUBLIC_WORKFLOW.read_text(
            encoding="utf-8"
        )


# --------------------------------------------------------------------------
# The declared interpreter range and the exercised one
# --------------------------------------------------------------------------
class TestTheDeclaredRangeIsTheTestedRange:
    """``requires-python`` is a promise; the matrix is the evidence for it.

    Parsed with a regex rather than ``tomllib``, which is 3.11+ -- and 3.10 is
    the floor these very tests assert.
    """

    def test_requires_python_floor_is_the_lowest_tested(self):
        text = PYPROJECT.read_text(encoding="utf-8")
        match = re.search(r'^requires-python\s*=\s*"([^"]+)"', text, re.M)
        assert match, "requires-python not found in pyproject.toml"
        assert match.group(1) == f">={SUPPORTED[0]}", (
            f"declared {match.group(1)!r}, but the lowest interpreter CI "
            f"installs is {SUPPORTED[0]}"
        )

    def test_the_classifiers_name_exactly_the_supported_versions(self):
        text = PYPROJECT.read_text(encoding="utf-8")
        declared = set(
            re.findall(r'"Programming Language :: Python :: (3\.\d+)"', text)
        )
        assert declared, "no per-version classifiers found"
        assert declared == set(SUPPORTED), (
            f"classifiers say {sorted(declared)}, CI installs {list(SUPPORTED)}"
        )

    def test_the_public_matrix_is_the_supported_set(self):
        assert python_versions(load(PUBLIC_WORKFLOW)) == set(SUPPORTED)

    @pytest.mark.skipif(
        not PRIVATE_WORKFLOW.is_file(),
        reason="public checkout: the private repo's root workflow is not here",
    )
    def test_the_private_matrix_stays_within_the_supported_set(self):
        """Narrower is allowed -- a private repo bills Windows 2x and macOS
        10x, so it runs fewer cells. Wider is not: an untested interpreter
        would be claimed by the classifiers above.
        """
        found = python_versions(load(PRIVATE_WORKFLOW))
        assert found, "the private workflow names no interpreter"
        assert found <= set(SUPPORTED), f"untested interpreters: {found - set(SUPPORTED)}"


class TestThePrivateWorkflowRunsInThePackage:
    """It lives one level above the package, so it needs a working directory.

    Without this the suite would not be found and the job would pass by
    running nothing -- the failure mode 9a exists to remove.
    """

    @pytest.mark.skipif(
        not PRIVATE_WORKFLOW.is_file(),
        reason="public checkout: the private repo's root workflow is not here",
    )
    def test_it_sets_the_working_directory(self):
        workflow = load(PRIVATE_WORKFLOW)
        default = ((workflow.get("defaults") or {}).get("run") or {}).get(
            "working-directory"
        )
        assert default == PKG_ROOT.name, (
            f"expected working-directory {PKG_ROOT.name!r}, got {default!r}"
        )

    def test_the_private_workflow_is_where_this_test_looks(self):
        """A typo in ``PRIVATE_WORKFLOW`` would silently skip every test above.

        In a private checkout the file must exist. In a public one the parent
        of the package root is outside the repository, which is the only
        legitimate reason for it to be absent -- and that is what the skips
        mean.
        """
        if (PKG_ROOT.parent / ".git").exists():
            assert PRIVATE_WORKFLOW.is_file(), (
                f"the repository root is {PKG_ROOT.parent}, so "
                f"{PRIVATE_WORKFLOW} must exist -- GitHub reads .github/ only "
                "at the root"
            )
        else:
            pytest.skip("public checkout: the package root is the repo root")
