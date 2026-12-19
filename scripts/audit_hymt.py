"""Measure prompt and target lengths using only HY-MT tokenizer files."""

import pandas as pd

from slang_adaptation.config import compose_config
from slang_adaptation.data.pipeline import DATA, REPORT
from slang_adaptation.hymt import audit

cfg = compose_config().model
rows = pd.read_parquet(DATA / "interim/unified.parquet")
lengths = audit(rows, cfg, offline=False)
splits = pd.concat(
    [
        pd.read_parquet(
            DATA / f"processed/{name}.parquet", columns=["id", "source", "en", "ru"]
        ).assign(split=name)
        for name in ["train", "validation", "test"]
    ]
)
clean = audit(splits.reset_index(drop=True), cfg)
clean["split"] = splits.split.to_numpy()
combined = pd.concat([lengths.assign(split="raw"), clean], ignore_index=True)
combined["revision"] = cfg.revision
combined["over_512"] = combined.total_tokens > 512
combined["max_length"] = cfg.max_length
combined.to_csv(REPORT / "hymt_lengths.csv", index=False)
print(
    combined.groupby(["split", "source"]).agg(
        n=("id", "size"),
        max_length=("total_tokens", "max"),
        over_limit=("over_limit", "sum"),
    )
)
