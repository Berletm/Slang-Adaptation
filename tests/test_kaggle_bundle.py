import json
from zipfile import ZipFile

import pandas as pd
import pytest

from slang_adaptation.config import ROOT

ARCHIVE = ROOT / "dist/slang-adaptation.zip"


@pytest.mark.skipif(not ARCHIVE.exists(), reason="Build the local Kaggle archive first")
def test_kaggle_bundle(tmp_path, monkeypatch):
    monkeypatch.setattr("tempfile.mkdtemp", lambda **kw: tmp_path / "session")
    with ZipFile(ARCHIVE) as archive:
        assert archive.testzip() is None
        for name in archive.namelist():
            if not name.startswith("data/"):
                assert archive.read(name) == (ROOT / name).read_bytes()
        archive.extractall(tmp_path / "dataset" / "nested")
    assert sorted(p.name for p in (tmp_path / "dataset/nested/data").rglob("*.*")) == [
        "train.parquet",
        "validation.parquet",
    ]
    for split in ("train", "validation"):
        rel = f"data/processed/{split}.parquet"
        frame = pd.read_parquet(tmp_path / "dataset/nested" / rel)
        assert set(frame.columns) == {"en", "ru", "id", "source"} | (
            {"sample_weight"} if split == "train" else set()
        )
        pd.testing.assert_frame_equal(
            frame,
            pd.read_parquet(ROOT / rel, columns=list(frame.columns)).reset_index(
                drop=True
            ),
        )
    notebook = json.loads((ROOT / "notebooks/03_hymt_baseline.ipynb").read_text())
    cells = [
        compile("".join(c["source"]), "notebook", "exec")
        for c in notebook["cells"]
        if c["cell_type"] == "code"
    ]
    for path in [ARCHIVE, ARCHIVE.parent, tmp_path / "dataset"]:
        ns = {}
        exec(cells[0], ns)  # noqa: S102 - execute the checked-in notebook setup
        ns["DATASET_PATH"] = path
        exec(cells[1], ns)  # noqa: S102 - exercise actual path discovery
        root = ns["ROOT"]
        assert (root / "src/slang_adaptation/worker.py").is_file()
        assert (root / "configs/model/hymt.yaml").is_file()
