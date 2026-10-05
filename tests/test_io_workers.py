"""``io_workers`` -- one concurrency setting for S3 work, and a pool to match.

On a 480,844-key prefix the magic-byte probe made one 132-byte range request
per unrecognised key with **eight** threads. At ~40 ms a request that is
480,844 x 0.04 s / 8 = **~40 minutes** of discovery before anything is
processed -- in the notebook's review, and again in the run. The work is
entirely network-bound, so the thread count is the whole cost.

Two things have to move together, and each is silent when it does not:

  * **The worker count has to reach the probe** from both surfaces --
    ``DeidRunner.discover`` and ``BatchSource.from_config``. A surface that
    drops it still works, at the old speed, and nothing says so. So these
    tests spy on what the probe was *handed*, never on how long it took.
  * **The client's connection pool has to be at least that big.** botocore's
    default ``max_pool_connections`` is 10, so 32 threads sharing one client
    queue on 10 sockets -- and urllib3 logs "Connection pool is full,
    discarding connection" for the rest. Raising the threads without the pool
    buys roughly 10 workers' worth of speed and a screen of warnings.

``moto`` accepts any client and any concurrency, so neither failure shows up
as an error under it. Every test here asserts the number that was passed.
"""
from __future__ import annotations

import pytest
from click.testing import CliRunner
from moto import mock_aws

from deid_lab import cli
from deid_lab.findings import ERROR, WARN
from deid_lab.observer import NullObserver
from deid_lab.runner import discovery
from deid_lab.runner.config import RunConfig
from deid_lab.runner.discovery import list_s3_objects, make_s3_client
from deid_lab.runner.runner import DeidRunner
from deid_lab.triage import BatchSource, open_batch
from deid_lab.utils.dicom_detection import S3_PROBE_WORKERS, probe_s3_keys


# ───────────────────────────────────────────────────────────────────────────
class FakePaginator:
    def __init__(self, keys):
        self.keys = keys

    def paginate(self, *, Bucket, Prefix):
        yield {"Contents": [{"Key": k} for k in self.keys
                            if k.startswith(Prefix)]}


class FakeClient:
    """Lists extension-less keys, so every one of them has to be probed."""

    def __init__(self, keys=("p/IMG0001", "p/IMG0002", "p/IMG0003")):
        self.keys = list(keys)

    def get_paginator(self, name):
        assert name == "list_objects_v2"
        return FakePaginator(self.keys)


@pytest.fixture
def probe_spy(monkeypatch):
    """What ``list_s3_objects`` handed the probe, call by call."""
    calls = []

    def spy(client, bucket, keys, *, max_workers=S3_PROBE_WORKERS):
        calls.append({"keys": list(keys), "max_workers": max_workers})
        return set()

    monkeypatch.setattr(discovery, "probe_s3_keys", spy)
    return calls


def cfg(**kw):
    kw.setdefault("input_path", "s3://bucket/p/")
    return RunConfig(recipe_path="r.dicom", **kw)


# ───────────────────────────────────────────────────────────────────────────
class TestTheDefault:
    def test_the_field_defaults_to_32(self):
        assert RunConfig(recipe_path="r.dicom").io_workers == 32

    def test_the_library_fallback_is_the_same_number(self):
        """Two defaults that can drift: the config's, and the one a caller
        reaching ``open_batch`` or ``probe_s3_keys`` directly gets."""
        assert S3_PROBE_WORKERS == RunConfig(recipe_path="r.dicom").io_workers

    def test_it_is_not_a_pipeline_setting(self):
        """``BatchPipeline`` processes one file at a time; the setting is
        discovery's and the client's, so it must not be forwarded there."""
        assert "io_workers" not in cfg().to_pipeline_kwargs()

    def test_it_is_not_a_selection_setting(self):
        """#30's one reader is about *which* files, not how fast."""
        assert "io_workers" not in cfg().selection()


# ───────────────────────────────────────────────────────────────────────────
class TestListingForwardsTheCount:
    def test_list_s3_objects_hands_the_probe_its_keyword(self, probe_spy):
        list_s3_objects("bucket", "p/", None, FakeClient(), probe_workers=7)
        assert [c["max_workers"] for c in probe_spy] == [7]

    def test_list_s3_objects_falls_back_to_the_library_default(self,
                                                               probe_spy):
        list_s3_objects("bucket", "p/", None, FakeClient())
        assert [c["max_workers"] for c in probe_spy] == [S3_PROBE_WORKERS]


class TestTheRunnerForwardsIt:
    def _runner(self, **kw):
        return DeidRunner(cfg(**kw), observer=NullObserver(),
                          pipeline=object(), s3_client=FakeClient())

    @pytest.mark.parametrize("n", [5, 32, 64])
    def test_discover_probes_with_exactly_io_workers(self, probe_spy, n):
        self._runner(io_workers=n).discover()
        assert [c["max_workers"] for c in probe_spy] == [n]

    def test_the_runners_own_client_gets_a_pool_that_big(self, monkeypatch):
        seen = {}
        monkeypatch.setattr("deid_lab.runner.runner.make_s3_client",
                            lambda **k: seen.update(k) or "a-client")
        runner = DeidRunner(cfg(io_workers=48), observer=NullObserver(),
                            pipeline=object())
        assert runner.s3_client == "a-client"
        assert seen["max_pool_connections"] >= 48

    def test_end_to_end_the_client_really_has_that_pool(self):
        """Not just the keyword -- the botocore config the client carries."""
        with mock_aws():
            runner = DeidRunner(cfg(io_workers=40), observer=NullObserver(),
                                pipeline=object())
            pool = runner.s3_client.meta.config.max_pool_connections
        assert pool >= 40


class TestTheBatchSourceForwardsIt:
    @pytest.mark.parametrize("apply_selection", [True, False])
    def test_from_config_probes_with_exactly_io_workers(self, probe_spy,
                                                        apply_selection):
        BatchSource.from_config(cfg(io_workers=11), s3_client=FakeClient(),
                                apply_selection=apply_selection)
        assert [c["max_workers"] for c in probe_spy] == [11]

    def test_open_batch_takes_it_directly(self, probe_spy):
        open_batch("s3://bucket/p/", s3_client=FakeClient(), io_workers=9)
        assert [c["max_workers"] for c in probe_spy] == [9]

    def test_the_source_carries_it_for_the_survey(self, probe_spy):
        """So the notebook passes ``SRC.io_workers`` to the header survey --
        the same number the source's client pool was sized for."""
        src = BatchSource.from_config(cfg(io_workers=13),
                                      s3_client=FakeClient())
        assert src.io_workers == 13

    def test_a_local_source_carries_it_too(self, tmp_path):
        src = BatchSource.from_config(cfg(input_path=str(tmp_path),
                                          io_workers=6))
        assert src.io_workers == 6

    def test_open_batch_defaults_to_the_library_fallback(self, tmp_path):
        assert open_batch(str(tmp_path)).io_workers == S3_PROBE_WORKERS

    def test_the_source_builds_its_client_with_a_pool_that_big(self,
                                                               monkeypatch):
        seen = {}

        def fake(**kwargs):
            seen.update(kwargs)
            raise RuntimeError("stop here")

        monkeypatch.setattr("deid_lab.triage.source.make_s3_client", fake)
        with pytest.raises(RuntimeError):
            BatchSource.from_config(cfg(io_workers=50))
        assert seen["max_pool_connections"] >= 50


# ───────────────────────────────────────────────────────────────────────────
class TestTheClientPool:
    def test_make_s3_client_applies_the_pool_size(self):
        with mock_aws():
            client = make_s3_client(region="us-east-1",
                                    max_pool_connections=40)
        assert client.meta.config.max_pool_connections == 40

    def test_without_it_botocores_own_default_stands(self):
        """Nothing changes for a caller that does not ask."""
        from botocore.config import Config

        with mock_aws():
            client = make_s3_client(region="us-east-1")
        assert client.meta.config.max_pool_connections == \
            Config().max_pool_connections

    def test_the_empty_credential_rule_survives_the_new_keyword(
            self, monkeypatch):
        """The ``or None`` is load-bearing; adding a ``config=`` must not
        disturb it."""
        monkeypatch.setenv("AWS_ACCESS_KEY_ID", "FROM-ENVIRONMENT")
        monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "SECRET-FROM-ENVIRONMENT")
        client = make_s3_client(region="us-east-1", access_key="",
                                secret_key="", max_pool_connections=40)
        assert client._request_signer._credentials.access_key == \
            "FROM-ENVIRONMENT"
        assert client.meta.config.max_pool_connections == 40


# ───────────────────────────────────────────────────────────────────────────
class TestValidation:
    def _levels(self, **kw):
        report = cfg(**kw).validate(check_recipe_conformance=False)
        return {f.check: f.level for f in report.findings
                if "io-workers" in f.check}

    @pytest.mark.parametrize("n", [0, -1])
    def test_below_one_is_an_error(self, n):
        assert self._levels(io_workers=n) == {"invalid-io-workers": ERROR}

    @pytest.mark.parametrize("bad", ["32", 8.0, True, None])
    def test_a_non_integer_is_an_error(self, bad):
        """A notebook cell or a .env reads ``"32"`` readily; ``True`` is an
        ``int`` to Python and would mean one thread."""
        assert self._levels(io_workers=bad) == {"invalid-io-workers": ERROR}

    @pytest.mark.parametrize("n", [1, 8, 32, 128])
    def test_the_sane_range_is_clean(self, n):
        assert self._levels(io_workers=n) == {}

    @pytest.mark.parametrize("n", [129, 1000])
    def test_very_large_is_a_warning(self, n):
        assert self._levels(io_workers=n) == {
            "io-workers-may-be-throttled": WARN}

    def test_the_error_names_a_remedy(self):
        report = cfg(io_workers=0).validate(check_recipe_conformance=False)
        (finding,) = [f for f in report.findings
                      if f.check == "invalid-io-workers"]
        assert finding.remedy and "io_workers" in finding.message

    def test_a_probe_with_zero_workers_really_does_raise(self):
        """Why 0 is an ERROR and not a WARN: it fails mid-discovery."""
        class One:
            def get_object(self, **_k):
                raise AssertionError("never reached")

        with pytest.raises(ValueError):
            probe_s3_keys(One(), "b", ["k"], max_workers=0)


# ───────────────────────────────────────────────────────────────────────────
class TestTheCommandLine:
    def _captured(self, tmp_path, monkeypatch, command, extra):
        recipe = tmp_path / "r.dicom"
        recipe.write_text("FORMAT dicom\n\n%header\n\nBLANK InstitutionName\n",
                          encoding="utf-8")
        (tmp_path / "in").mkdir(exist_ok=True)
        captured = {}
        real = cli.RunConfig

        def spy(**kwargs):
            captured.update(kwargs)
            return real(**kwargs)

        monkeypatch.setattr(cli, "RunConfig", spy)
        monkeypatch.setattr(cli, "DeidRunner", lambda *a, **k: None)
        argv = [command, "--recipe", str(recipe),
                "--input", str(tmp_path / "in"), *extra]
        if command == "redact":
            argv += ["--output", str(tmp_path / "out")]
        CliRunner().invoke(cli.cli, argv)
        assert captured, "the CLI built no config"
        return captured

    @pytest.mark.parametrize("command", ["scan", "redact"])
    def test_the_option_reaches_the_config(self, tmp_path, monkeypatch,
                                           command):
        captured = self._captured(tmp_path, monkeypatch, command,
                                  ["--io-workers", "8"])
        assert captured["io_workers"] == 8

    def test_omitted_it_is_the_fields_default(self, tmp_path, monkeypatch):
        captured = self._captured(tmp_path, monkeypatch, "scan", [])
        assert captured["io_workers"] == RunConfig(
            recipe_path="r.dicom").io_workers

    def test_a_non_integer_is_a_usage_error(self, tmp_path):
        recipe = tmp_path / "r.dicom"
        recipe.write_text("FORMAT dicom\n", encoding="utf-8")
        result = CliRunner().invoke(cli.cli, [
            "scan", "--recipe", str(recipe), "--input", str(tmp_path),
            "--io-workers", "many"])
        # "not a valid integer", not "No such option" -- which is also exit 2
        # and also names the flag, and is what this said before it existed.
        assert result.exit_code == 2
        assert "not a valid integer" in result.output, result.output
