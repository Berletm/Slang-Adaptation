"""Build the runtime ZIP from a completed local data preparation run."""

from hashlib import sha256
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "dist/slang-adaptation.zip"


def build():
    files = [
        ROOT / "requirements-hymt.txt",
        *sorted((ROOT / "configs").rglob("*.yaml")),
    ]
    files.extend(
        ROOT / "src/slang_adaptation" / f"{name}.py"
        for name in ["__init__", "config", "hymt", "training", "worker", "kaggle"]
    )
    payload = {p.relative_to(ROOT).as_posix(): p.read_bytes() for p in files}
    for split in ("train", "validation"):
        columns = ["id", "source", "en", "ru"]
        if split == "train":
            columns.append("sample_weight")
        name = f"data/processed/{split}.parquet"
        df = pd.read_parquet(ROOT / name, columns=columns)
        if df.empty or df.isna().any().any() or not df.id.is_unique:
            raise ValueError(f"Invalid {split} records")
        payload[name] = df.to_parquet(index=False)
        print(split, len(df))
    OUT.parent.mkdir(exist_ok=True)
    tmp = OUT.with_suffix(".tmp")
    with ZipFile(tmp, "w") as archive:
        for name, content in payload.items():
            archive.writestr(ZipInfo(name), content, compress_type=ZIP_DEFLATED)
    tmp.replace(OUT)
    print(OUT, OUT.stat().st_size, sha256(OUT.read_bytes()).hexdigest())


if __name__ == "__main__":
    build()
