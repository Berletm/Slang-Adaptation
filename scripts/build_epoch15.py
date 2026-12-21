"""Bundle E01 validation and all saved adapters for Kaggle comparison."""

import json
from hashlib import sha256
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import pandas as pd
from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "dist/hymt-e01-checkpoints.zip"
RUN = "kaggle/working/runs/20261219-133448-180232/"


def build(downloads):
    payload = {}
    for name in [
        "requirements-hymt.txt",
        "src/slang_adaptation/__init__.py",
        "src/slang_adaptation/config.py",
        "src/slang_adaptation/hymt.py",
        "src/slang_adaptation/compare.py",
    ]:
        payload[name] = (ROOT / name).read_bytes()
    for path in (ROOT / "configs").rglob("*.yaml"):
        payload[path.relative_to(ROOT).as_posix()] = path.read_bytes()
    with ZipFile(downloads / "arch.zip") as z:
        cfg = OmegaConf.create(z.read(RUN + "model.yaml").decode())
        hashes = {}
        for folder in [
            "checkpoint-epoch-0005",
            "checkpoint-epoch-0010",
            "checkpoint-epoch-0015",
            "best",
        ]:
            key = "checkpoints/" + folder + "/"
            for member in z.namelist():
                if member.startswith(RUN + folder + "/") and not member.endswith("/"):
                    payload[key + Path(member).name] = z.read(member)
            if (
                json.loads(payload[key + "adapter_config.json"])[
                    "base_model_name_or_path"
                ]
                != cfg.name
            ):
                raise ValueError(f"Adapter model mismatch: {folder}")
            hashes[folder] = sha256(
                payload[key + "adapter_model.safetensors"]
            ).hexdigest()
        if z.read(RUN + "best/adapter_model.safetensors") != z.read(
            RUN + "checkpoint-epoch-0005/adapter_model.safetensors"
        ):
            raise ValueError("Unexpected best checkpoint")
        with z.open(RUN + "validation.csv") as f:
            best = pd.read_csv(f, keep_default_na=False)
    base = pd.read_csv(downloads / "hymt_baseline.csv", keep_default_na=False)
    info = pd.read_csv(downloads / "hymt_bleu.csv")
    assert info.model.eq(cfg.name).all() and info.revision.eq(cfg.revision).all()
    cfg.mode = "compare"
    cfg.adapter_sha256 = hashes
    cfg.checkpoint = "checkpoint-epoch-0015"
    payload["configs/model/hymt.yaml"] = OmegaConf.to_yaml(cfg).encode()
    keys = ["id", "source", "en", "ru"]
    df = pd.read_parquet(ROOT / "data/processed/validation.parquet", columns=keys)
    for source, label in [(base, "baseline"), (best, "epoch_05")]:
        pd.testing.assert_frame_equal(
            df[keys].reset_index(drop=True),
            source[keys].reset_index(drop=True),
            check_dtype=False,
        )
        df[label] = source.prediction.to_numpy()
    payload["validation.parquet"] = df.to_parquet(index=False)
    OUT.parent.mkdir(exist_ok=True, parents=True)
    with ZipFile(OUT, "w") as archive:
        for name, content in payload.items():
            archive.writestr(ZipInfo(name), content, compress_type=ZIP_DEFLATED)
    print(OUT, OUT.stat().st_size, len(df), cfg.adapter_sha256)


if __name__ == "__main__":
    build(Path.home() / "Downloads")
