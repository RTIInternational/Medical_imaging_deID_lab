"""One configuration schema for every surface that runs a de-identification.

``RunConfig`` is the whole run: what to read, what to do to it, where to put
the result. ``DeidRunner`` (Phase 4f) will execute one.

    from deid_lab.runner import RunConfig

    cfg = RunConfig(recipe_path="r.dicom", input_path="s3://bucket/in/",
                    output="s3://bucket/out/", mode="redact")
    report = cfg.validate()        # preflight, before models load
    if not report.clean:
        print(report.summary())
"""
from deid_lab.runner.config import MODES, RunConfig

__all__ = ["MODES", "RunConfig"]
