"""Prepare the two independent Kaggle Datasets for E01. Never package weights."""

import argparse
from hashlib import sha256
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import pandas as pd
from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "dist"


def build_src():
    files = [
        ROOT / "requirements-hymt.txt",
        *sorted((ROOT / "configs").rglob("*.yaml")),
    ]
    files.extend(
        ROOT / "src/slang_adaptation" / f"{name}.py"
        for name in ("__init__", "config", "hymt", "compare")
    )
    path = OUT / "slang-adaptation-src.zip"
    path.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(path, "w") as archive:
        for file in files:
            archive.writestr(
                ZipInfo(file.relative_to(ROOT).as_posix()),
                file.read_bytes(),
                compress_type=ZIP_DEFLATED,
            )
    print(path)


def build_data():
    keys = ["id", "source", "en", "ru"]
    df = pd.read_parquet(ROOT / "data/processed/validation.parquet", columns=keys)
    saved = pd.read_csv(ROOT / "reports/E01/comparison.csv", keep_default_na=False)
    pd.testing.assert_frame_equal(
        df.reset_index(drop=True), saved[keys], check_dtype=False
    )
    df["baseline"] = saved.baseline.to_numpy()
    df["epoch_05"] = saved.lora.to_numpy()
    cfg = OmegaConf.load(ROOT / "configs/model/e01.yaml")
    if (
        sha256(df.to_csv(index=False, lineterminator="\n").encode()).hexdigest()
        != cfg.validation_sha256
    ):
        raise ValueError("E01 validation rows or reference predictions changed")
    path = OUT / "e01-data/validation.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)
    print(path, len(df))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", choices=["src", "data"])
    args = parser.parse_args()
    if args.only != "data":
        build_src()
    if args.only != "src":
        build_data()
