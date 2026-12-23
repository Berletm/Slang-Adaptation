import json
import sys
from contextlib import nullcontext
from zipfile import ZipFile

import pytest

from slang_adaptation import d01


def test_run(tmp_path, monkeypatch):
    data = tmp_path / "translated.csv"
    data.write_text("text,translation\nТест,test\nХорошо,good\n")
    params = tmp_path / "settings.json"
    params.write_text('{"temperature":0,"slots":1}')
    run = tmp_path / "run"
    args = [
        "d01",
        "--data",
        str(data),
        "--params",
        str(params),
        "--session",
        str(tmp_path),
        "--cache",
        str(tmp_path),
        "--run",
    ]
    monkeypatch.setattr(d01, "gpu_memory", lambda: {0: (10000, 4500), 1: (10000, 4500)})
    monkeypatch.setattr(d01, "check_space", lambda *_: None)
    monkeypatch.setattr(d01, "build", lambda *_: None)
    monkeypatch.setattr(d01, "prepare", lambda *_: None)
    monkeypatch.setattr(d01, "server", lambda *a: nullcontext(str(a[2])))

    def fake(url, body):
        if url.endswith("/tokenize"):
            assert "<think>\n\n</think>" in body["content"]
            return {"tokens": [1, 2]}
        assert "top_p" not in body
        return {"content": "I can't wait.", "tokens_predicted": 5}

    monkeypatch.setattr(d01, "request", fake)
    monkeypatch.setattr(sys, "argv", [*args, str(run)])
    d01.main()
    with ZipFile(run.with_suffix(".zip")) as z:
        assert z.testzip() is None
        assert json.loads(z.read("metrics.json"))["flagged_for_review"] == 2
        assert "dvach_original:1" in z.read("translations.csv").decode().splitlines()[1]
    monkeypatch.setattr(
        sys,
        "argv",
        [*args, str(tmp_path / "retry"), "--resume", str(run / "progress.jsonl")],
    )
    d01.main()
    assert json.loads((tmp_path / "retry/metrics.json").read_text())["resumed"] == 2
    params.write_text('{"seed":7}')
    with pytest.raises(ValueError, match="Resume"):
        d01.main()


def test_chunk(monkeypatch):
    def fake(url, body):
        if url.endswith("/tokenize"):
            return {"tokens": [1] * len(body["content"])}
        return {"content": "test", "tokens_predicted": 1}

    monkeypatch.setattr(d01, "request", fake)
    row = {"id": "x", "ru": "текст " * 400}
    out = d01.translate(row, "url", 0, d01.compose_config("model=d01").model)
    assert out["parts"] > 1 and out["en_new"].split() == ["test"] * out["parts"]


def test_partial_extended(tmp_path):
    data = tmp_path / "2ch_dataset.csv"
    data.write_text("text,translation\nТест,test\nХорошо,good\n")
    _, _, _, items = d01.read_input(data)
    assert items[0]["id"] == "dvach_extended:1"
    run = tmp_path / "D02"
    run.mkdir()
    for name in ("generation_config.yaml", "progress.jsonl"):
        (run / name).write_text("test")
    d01.export(
        run,
        items,
        {"dvach_extended:1": {"en_new": "test"}},
        [{"id": "dvach_extended:2", "error": "empty"}],
        {},
    )
    assert not run.with_suffix(".zip").exists()
    with ZipFile(run.with_suffix(".incomplete.zip")) as z:
        assert json.loads(z.read("metrics.json"))["failed"] == 1
        assert json.loads(z.read("failed.json"))[0]["id"] == "dvach_extended:2"


def test_auto_source(tmp_path):
    p = tmp_path / "russian_comments_from_2ch_pikabu.csv"
    p.write_text("comment,toxic,translated\nПривет,1,Hi\n")
    file, exp, src, rows = d01.read_input(tmp_path)
    assert (file, exp, src) == (p, "D03", "pikabu_2ch")
    assert rows == [
        {"id": "pikabu_2ch:1", "ru": "Привет", "en_original": "Hi", "toxic": "1"}
    ]
    (tmp_path / "translated.csv").write_text("text,translation\nТест,test\n")
    with pytest.raises(ValueError, match="DATA_PATH"):
        d01.read_input(tmp_path)
    assert d01.read_input(p)[3] == rows
