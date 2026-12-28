import tomllib
from runpy import run_path
from unittest.mock import Mock
from zipfile import ZipFile

import pytest
import torch
from transformers import BatchEncoding, GenerationConfig

from slang_adaptation import demo
from slang_adaptation.config import ROOT, compose_config


def test_src_without_private_inputs(tmp_path, monkeypatch):
    build = run_path(str(ROOT / "scripts/build_kaggle.py"))["build_src"]
    monkeypatch.setitem(build.__globals__, "OUT", tmp_path)
    build()
    with ZipFile(tmp_path / "slang-adaptation-src.zip") as archive:
        files = set(archive.namelist())
        expected = {
            "README.md",
            "uv.lock",
            "pyproject.toml",
            ".python-version",
        }
        for entry in (
            "kaggle",
            "worker",
            "hymt",
            "training",
            "d01",
            "translation_inputs",
            "config",
            "demo",
            "evaluate",
            "__init__",
        ):
            assert f"src/slang_adaptation/{entry}.py" in files
        assert not any(name.startswith("requirements-") for name in files)
        groups = tomllib.loads(archive.read("pyproject.toml").decode())[
            "dependency-groups"
        ]
        assert {
            "hydra-core==1.3.2",
            "huggingface-hub==0.36.0",
            "tqdm>=4.66",
            "wrapt",
        } <= set(groups["d01"])
        assert {"peft==0.18.0", "transformers==4.57.6", "sacrebleu==2.5.1"} <= set(
            groups["hymt"]
        )
        for directory, pattern in [
            ("configs", "*.yaml"),
            ("src/slang_adaptation", "*.py"),
        ]:
            for path in (ROOT / directory).rglob(pattern):
                if not any(
                    part.startswith(".") or part == "__pycache__"
                    for part in path.relative_to(ROOT).parts
                ):
                    expected.add(path.relative_to(ROOT).as_posix())
        assert sorted(archive.namelist()) == sorted(expected)
        for entry in expected:
            assert archive.read(entry) == (ROOT / entry).read_bytes()


def test_demo_decoders_and_incomplete_output():
    cfg = compose_config("model.batch_size=1").model
    tok = Mock(pad_token_id=0, eos_token_id=2)
    tok.return_value = BatchEncoding({"input_ids": torch.tensor([[2, 5]])})
    tok.batch_decode.return_value = ["Привет"]
    model = Mock(device="cpu", generation_config=GenerationConfig())
    model.generate.return_value = torch.tensor([[2, 5, 6, 2]])
    assert demo.generate(model, tok, ["Hello"], cfg, 4) == {
        1: ["Привет"],
        4: ["Привет"],
    }
    assert [c.kwargs["num_beams"] for c in model.generate.call_args_list] == [1, 4]
    model.generate.return_value = torch.tensor([[2, 5, 6]])
    with pytest.raises(RuntimeError, match="Генерация не завершена"):
        demo.generate(model, tok, ["Hello"], cfg, 4)


def test_restore_cli_help(monkeypatch, capsys):
    monkeypatch.setattr("sys.argv", ["restore_e01.py", "--help"])
    with pytest.raises(SystemExit) as exc:
        run_path(str(ROOT / "scripts/restore_e01.py"), run_name="__main__")
    assert exc.value.code == 0
    help_text = capsys.readouterr().out
    assert (
        "Verify the private E01 archive and restore only the two pinned Parquet files."
        in help_text
    )
    assert "--check" in help_text
