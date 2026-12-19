import hashlib
import json

import pandas as pd
from omegaconf import OmegaConf

from ..config import ROOT, SOURCES
from .analysis import describe, truncation
from .loading import load
from .quality import apply_review, flag
from .semantic import score
from .splitting import balance, split
from .tokenization import tokenize

DATA = ROOT / "data"
REPORT = ROOT / "reports/statistics"


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def analyze(cfg):
    interim = DATA / "interim"
    interim.mkdir(parents=True, exist_ok=True)
    REPORT.mkdir(parents=True, exist_ok=True)
    x = load()
    x.to_parquet(interim / "unified.parquet", index=False)
    x = flag(score(tokenize(describe(x)), cfg), cfg)
    x.to_parquet(interim / "analyzed.parquet", index=False)
    truncation(x).to_csv(REPORT / "truncation.csv", index=False)
    return x


def prepare(x, cfg):
    out = DATA / "processed"
    out.mkdir(parents=True, exist_ok=True)
    review = DATA / "review/suspicious_pairs.csv"
    clean = apply_review(x, review, cfg)
    parts = split(clean, cfg)
    for name, d in {"clean": clean, **parts}.items():
        d.to_parquet(out / f"{name}.parquet", index=False)
    balance(parts["train"]).to_csv(REPORT / "weights.csv", index=False)
    stats = pd.concat(
        {
            name: d.source.value_counts()
            for name, d in {"raw": x, "clean": clean, **parts}.items()
        },
        axis=1,
    )
    stats.to_csv(REPORT / "counts.csv")
    files = (
        [DATA / "raw" / name for name in SOURCES.values()]
        + list(out.glob("*.parquet"))
        + [review, ROOT / "uv.lock"]
    )
    manifest = {
        "config": OmegaConf.to_container(cfg, resolve=True),
        "models": json.loads((ROOT / ".cache/revisions.json").read_text()),
        "sha256": {str(p.relative_to(ROOT)): digest(p) for p in files},
    }
    (REPORT / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return parts, stats
