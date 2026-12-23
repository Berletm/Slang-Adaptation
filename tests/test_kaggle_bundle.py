import json
from zipfile import ZipFile

import pandas as pd
import pytest

from slang_adaptation.config import ROOT

DIST = ROOT / "dist"


@pytest.mark.parametrize("name", ["03_hymt_baseline", "04_e01_epoch15"])
def test_kaggle_bundle(tmp_path, monkeypatch, name):
    monkeypatch.setattr("tempfile.mkdtemp", lambda **kw: tmp_path / "session")
    paths = {}
    for key, stem in [
        ("SRC_PATH", "slang-adaptation-src"),
        ("DATA_PATH", "slang-adaptation-data"),
        ("CHECKPOINT_PATH", "hymt-e01-adapters"),
    ]:
        path = DIST / f"{stem}.zip"
        if not path.exists():
            pytest.skip(f"Build {path.name} first")
        paths[key] = tmp_path / stem
        with ZipFile(path) as archive:
            if key == "SRC_PATH":
                expected = {
                    "README.md",
                    "pyproject.toml",
                    "requirements-hymt.txt",
                    "requirements-d01.txt",
                    "uv.lock",
                    ".python-version",
                }
                for folder, pattern in (
                    ("src/slang_adaptation", "*.py"),
                    ("configs", "*.yaml"),
                ):
                    expected.update(
                        f.relative_to(ROOT).as_posix()
                        for f in (ROOT / folder).rglob(pattern)
                        if not any(
                            part.startswith(".") or part == "__pycache__"
                            for part in f.relative_to(ROOT).parts
                        )
                    )
                assert sorted(archive.namelist()) == sorted(expected)
                for entry in expected:
                    assert archive.read(entry) == (ROOT / entry).read_bytes()
            archive.extractall(paths[key])
    paths["CHECKPOINT_PATH"] /= "checkpoint-epoch-0015"
    base = paths["BASE_MODEL_PATH"] = tmp_path / "base"
    base.mkdir()
    with (base / "model.safetensors").open("wb") as file:
        file.truncate(4077072784)  # sparse placeholder for the notebook preflight
    for filename in [
        "config.json",
        "generation_config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "chat_template.jinja",
    ]:
        (base / filename).touch()
    for split in ("train", "validation"):
        frame = pd.read_parquet(paths["DATA_PATH"] / f"{split}.parquet")
        columns = ["id", "source", "en", "ru"]
        if split == "train":
            columns.append("sample_weight")
        pd.testing.assert_frame_equal(
            frame[columns],
            pd.read_parquet(
                ROOT / f"data/processed/{split}.parquet", columns=columns
            ).reset_index(drop=True),
        )
    notebook = json.loads((ROOT / f"notebooks/{name}.ipynb").read_text())
    cells = [
        compile("".join(c["source"]), "notebook", "exec")
        for c in notebook["cells"]
        if c["cell_type"] == "code"
    ]
    ns = {}
    exec(cells[0], ns)  # noqa: S102 - run the checked-in notebook preflight
    ns.update(paths)
    exec(cells[1], ns)  # noqa: S102 - run the checked-in notebook preflight
    (base / "model.safetensors").unlink()
    with pytest.raises(FileNotFoundError, match="BASE_MODEL_PATH"):
        exec(cells[1], ns)  # noqa: S102 - run the checked-in notebook preflight
