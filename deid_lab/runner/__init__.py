"""One configuration schema, one preflight, one executor -- for every surface.

``RunConfig`` says what a run is, ``validate()`` says whether it will do what
it looks like it will, and ``DeidRunner`` executes it::

    from deid_lab.runner import DeidRunner, RunConfig

    cfg = RunConfig(recipe_path="r.dicom", input_path="s3://bucket/in/",
                    output="s3://bucket/out/", mode="redact")

    report = cfg.validate()          # preflight, before any model loads
    if not report.clean:
        print(report.summary())

    runner = DeidRunner(cfg, observer=my_observer)
    plan   = runner.select(runner.discover())
    result = runner.run(plan)
    result.write_csv("detected.csv")

The submodules are the pieces: :mod:`~deid_lab.runner.discovery` finds and
narrows candidates, :mod:`~deid_lab.runner.processing` de-identifies one unit,
:mod:`~deid_lab.runner.export` writes the CSV. All three were in ``cli.py``
until Phase 4f; the runner could not use them there, because Phase 7 deletes
that file.
"""
from deid_lab.runner.config import MODES, PIPELINE_FIELDS, RunConfig
from deid_lab.runner.runner import DeidRunner, RunPlan, RunResult

__all__ = [
    "MODES",
    "PIPELINE_FIELDS",
    "DeidRunner",
    "RunConfig",
    "RunPlan",
    "RunResult",
]
