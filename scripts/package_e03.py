"""Prepare the private Kaggle model and complete dataset without touching E03 inputs."""

import argparse
import json
from hashlib import sha256
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import pandas as pd
import yaml

from slang_adaptation.config import ROOT
from slang_adaptation.data.normalization import key, normalize


def package(path, files):
    with ZipFile(path, "w", compression=ZIP_DEFLATED) as z:
        for name, content in files.items():
            z.writestr(name, content)
    with ZipFile(path) as z:
        assert sorted(z.namelist()) == sorted(files)
        assert all(z.read(k) == v for k, v in files.items())
    print(path, len(files), path.stat().st_size)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    data = ROOT / "data/e03"
    dist = ROOT / "dist"
    dist.mkdir(exist_ok=True)
    files = {"manifest.json": (data / "manifest.json").read_bytes()}
    manifest = json.loads(files["manifest.json"])
    seen = set()
    for split in ("train", "validation", "test"):
        name = f"{split}.parquet"
        files[name] = (data / name).read_bytes()
        meta = manifest["splits"][split]
        assert sha256(files[name]).hexdigest() == meta["sha256"]
        df = pd.read_parquet(data / name)
        assert len(df) == meta["rows"] and df.id.is_unique
        keys = {(col, key(normalize(s))) for col in ("id", "en", "ru") for s in df[col]}
        assert seen.isdisjoint(keys)
        seen.update(keys)
    package(dist / "slang-adaptation-e03-full.zip", files)
    adapters = {}
    with ZipFile(args.run) as z:
        model = yaml.safe_load(z.read("model.yaml"))
        best = int(z.read("best/epoch.txt"))
        epochs = pd.read_csv(z.open("metrics.csv")).set_index("epoch")
        assert best == epochs.val_bleu.idxmax()
        for folder, epoch in [
            ("best", best),
            *((f"checkpoint-epoch-{e:04d}", e) for e in epochs.index),
        ]:
            for filename in ("adapter_config.json", "adapter_model.safetensors"):
                member = f"{folder}/{filename}"
                adapters[member] = z.read(member)
                if folder == "best":
                    assert adapters[member] == z.read(
                        f"checkpoint-epoch-{epoch:04d}/{filename}"
                    )
            adapters[f"{folder}/README.md"] = (
                f"# Slang Adaptation · E03 · Epoch {epoch}\n\n"
                f"LoRA EN → RU for {model['name']} at revision {model['revision']}.\n\n"
                f"Validation SacreBLEU {epochs.loc[epoch, 'val_bleu']:.3f}. "
                "Load with the separate base model and tokenizer.\n"
            ).encode()
    package(dist / "hymt-e03-adapters.zip", adapters)


if __name__ == "__main__":
    main()
