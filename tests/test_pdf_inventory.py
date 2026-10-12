"""``tools/pdf_inventory.py``: counts only, never names (PDF 2a-5).

The tool is the in-package caller that keeps 2a's public names live for
``test_dead_exports.py`` until the runner arrives in Phase 5, and useful on
its own: in the secure environment it says whether 7z or RAR archives exist.
File names are PHI there, so it must print counts and nothing else.
"""
from __future__ import annotations

import importlib.util
import io
import logging
import re
from pathlib import Path

import pytest

import pdf_synth  # noqa: E402  (tests/ is on sys.path)

TOOL = Path(__file__).resolve().parents[1] / "tools" / "pdf_inventory.py"


@pytest.fixture(scope="module")
def tool():
    spec = importlib.util.spec_from_file_location("pdf_inventory", TOOL)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def corpus(tmp_path_factory) -> Path:
    root = tmp_path_factory.mktemp("synth")
    pdf_synth.build_corpus(root, seed=7, profile="small")
    return root


def counts(text: str) -> dict:
    """``{"pdf ok": 16, ...}`` from the tool's indented count lines."""
    return {m.group(1): int(m.group(2))
            for m in re.finditer(r"^  ([a-z_ ]+?)\s+(\d+)$", text, re.M)}


NAMES = ("s1_", "s2_", "s5_", "s8_", "s9_", "scan.pdf", "inner.zip", "deep",
         "manifest", "baseline", "password", "truncated")


class TestTheInventory:

    def test_counts_for_s8_and_s9_and_no_names(self, tool, corpus, tmp_path, capsys, caplog):
        caplog.set_level(logging.DEBUG, logger="deid_lab")
        review = tmp_path / "review"
        assert tool.main([str(corpus), str(review)]) == 0
        out = capsys.readouterr().out
        assert "work folder check: ok" in out
        # 19 keys since S10 joined the generator (2b-3), 20 since S11 (4a-5).
        assert "keys listed 20, matched 20, not PDF or archive 1" in out
        got = counts(out)
        assert got["pdf"] == 16 and got["archive"] == 3          # listed keys
        assert got["pdf ok"] == 18          # 16 listed, less the fake, plus 3 members
        assert got["pdf not_pdf"] == 1
        assert got["archive ok"] == 4       # three listed archives and inner.zip
        assert "records with an unsafe member name: 0" in out
        assert "records marked incomplete: 0" in out
        for text in (out, caplog.text):
            for needle in (*NAMES, str(corpus), str(tmp_path)):
                assert needle not in text, needle

    def test_nothing_is_left_in_the_review_folder(self, tool, corpus, tmp_path, capsys):
        review = tmp_path / "review"
        tool.main([str(corpus), str(review)])
        capsys.readouterr()
        assert list(review.rglob("*")) == []

    def test_refuses_a_review_folder_inside_a_repository(self, tool, corpus, tmp_path, capsys):
        repo = tmp_path / "repo"
        (repo / ".git").mkdir(parents=True)
        with pytest.raises(SystemExit) as exc:
            tool.main([str(corpus), str(repo / "review")])
        assert "git repository" in str(exc.value)
        assert not (repo / "review").exists()
        assert capsys.readouterr().out == ""

    def test_a_filter_and_an_exclusion_narrow_the_listed_keys(self, tool, corpus, tmp_path, capsys):
        tool.main([str(corpus), str(tmp_path / "review"), "--path-filter", "s8_",
                   "--exclude-dir", "s8_in"])
        out = capsys.readouterr().out
        # 20 keys less s8_in.zip and s8_in.tar.gz; then s8_misnamed.bin,
        # s8_nested.zip and s8_not_really.pdf match.
        assert "keys listed 18, matched 3" in out
        got = counts(out)
        assert got["archive ok"] == 2 and got["pdf ok"] == 2 and got["pdf not_pdf"] == 1

    def test_s3_gives_the_same_counts(self, tool, corpus, tmp_path, capsys, monkeypatch):
        class FakeS3:
            def __init__(self, objects):
                self.objects = objects

            def get_paginator(self, name):
                return self

            def paginate(self, *, Bucket, Prefix):
                yield {"Contents": [{"Key": k} for k in self.objects]}

            def get_object(self, *, Bucket, Key, Range=None):
                data = self.objects[Key]
                if Range:
                    data = data[:1024]
                return {"Body": io.BytesIO(data), "ContentLength": len(data)}

        objects = {f"in/{p.name}": p.read_bytes() for p in sorted(corpus.iterdir())}
        monkeypatch.setattr(tool, "make_s3_client", lambda **_kw: FakeS3(objects))
        tool.main([str(corpus), str(tmp_path / "local")])
        local = capsys.readouterr().out
        tool.main(["s3://bucket/in/", str(tmp_path / "remote")])
        remote = capsys.readouterr().out
        assert counts(remote) == counts(local)
        assert "in/" not in remote
