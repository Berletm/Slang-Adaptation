"""Prepare independent private Kaggle inputs from local artifacts."""

import argparse
import json
from hashlib import sha256
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import pandas as pd
from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "dist"


def build_src():
    files = [
        ROOT / name
        for name in (
            "requirements-hymt.txt",
            "pyproject.toml",
            "uv.lock",
            "README.md",
            ".python-version",
        )
    ]
    for folder, pattern in (
        ("src", "*.py"),
        ("configs", "*.yaml"),
        ("scripts", "*.py"),
        ("tests", "*.py"),
        ("notebooks", "*.ipynb"),
    ):
        files.extend(
            sorted(
                f
                for f in (ROOT / folder).rglob(pattern)
                if ".ipynb_checkpoints" not in f.parts
            )
        )
    path = OUT / "slang-adaptation-src.zip"
    path.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(path, "w") as archive:
        for file in files:
            content = file.read_bytes()
            if file.suffix == ".ipynb":
                notebook = json.loads(content)
                notebook["metadata"].pop("widgets", None)
                for cell in notebook["cells"]:
                    if cell["cell_type"] == "code":
                        cell.update(outputs=[], execution_count=None)
                content = json.dumps(notebook, ensure_ascii=False, indent=1).encode()
            archive.writestr(
                ZipInfo(file.relative_to(ROOT).as_posix()),
                content,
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
    train = pd.read_parquet(
        ROOT / "data/processed/train.parquet", columns=keys + ["sample_weight"]
    )
    if (
        train.empty
        or train.isna().any().any()
        or not train.id.is_unique
        or set(train.id) & set(df.id)
    ):
        raise ValueError("Invalid training split")
    path = OUT / "slang-adaptation-data.zip"
    path.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(path, "w", compression=ZIP_DEFLATED) as archive:
        archive.writestr("train.parquet", train.to_parquet(index=False))
        archive.writestr("validation.parquet", df.to_parquet(index=False))
    print(path, len(train), len(df))


def build_adapters(source):
    cfg = OmegaConf.load(ROOT / "configs/model/e01.yaml")
    checks = dict(cfg.adapter_sha256)
    checks["best"] = checks["checkpoint-epoch-0005"]
    path = OUT / "hymt-e01-adapters.zip"
    path.parent.mkdir(parents=True, exist_ok=True)
    with (
        ZipFile(source) as src,
        ZipFile(path.with_suffix(".tmp"), "w", compression=ZIP_DEFLATED) as dst,
    ):
        for folder, expected in checks.items():
            prefix = f"kaggle/working/runs/20261219-133448-180232/{folder}/"
            for filename in (
                "adapter_config.json",
                "adapter_model.safetensors",
                "README.md",
            ):
                data = src.read(prefix + filename)
                if (
                    filename.endswith(".safetensors")
                    and sha256(data).hexdigest() != expected
                ):
                    raise ValueError(f"Unexpected weights for {folder}")
                dst.writestr(f"{folder}/{filename}", data)
    path.with_suffix(".tmp").replace(path)
    print(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", choices=["src", "data", "adapters"])
    parser.add_argument("--e01-run", type=Path)
    args = parser.parse_args()
    if args.only == "adapters" and not args.e01_run:
        parser.error("Pass --e01-run with the original E01 run ZIP")
    if args.only in (None, "src"):
        build_src()
    if args.only in (None, "data"):
        build_data()
    if args.only in (None, "adapters") and args.e01_run:
        build_adapters(args.e01_run)


if __name__ == "__main__":
    main()
