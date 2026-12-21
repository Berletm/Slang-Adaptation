"""Run from the project root using the local EDA model and existing V1 scores."""

import hashlib
import json
import sys
import zipfile
from pathlib import Path

import pandas as pd
import yaml

from slang_adaptation.config import compose_config
from slang_adaptation.data.normalization import PREFIX, normalize
from slang_adaptation.data.semantic import score

out = Path("reports/D01")
out.mkdir(parents=True, exist_ok=True)
raw = Path("data/raw/translated.csv")
archive = Path(sys.argv[1]).expanduser()
with zipfile.ZipFile(archive) as z:
    assert z.testzip() is None
    d = pd.read_csv(z.open("translations.csv"), keep_default_na=False)
    m = yaml.safe_load(z.read("generation_config.yaml"))
    assert hashlib.sha256(raw.read_bytes()).hexdigest() == m["input_sha256"]
    old = pd.read_csv(raw, keep_default_na=False)
    assert d.ru.equals(old.text) and d.en_original.equals(old.translation)
    assert d.id.tolist() == [f"dvach_original:{i + 1}" for i in range(len(old))]
    log = [json.loads(line) for line in z.read("progress.jsonl").splitlines()]
    assert len(log) == len({r["id"] for r in log}) == 2999
    l = d.set_index("id")
    for r in log:
        assert (
            r["signature"] == m["signature"] and r["en_new"] == l.at[r["id"], "en_new"]
        )
        for k in ["gpu", "input_tokens", "output_tokens", "seconds", "parts"]:
            assert r[k] == float(l.at[r["id"], k])
    assert (
        d.loc[d.en_new.eq(""), "id"].tolist()
        == [r["id"] for r in json.loads(z.read("failed.json"))]
        == ["dvach_original:2039"]
    )
    Path("experiments/D01/generation_config.yaml").write_bytes(
        z.read("generation_config.yaml")
    )
d = d[d.en_new.ne("")].copy()
d["ru"] = d.ru.map(normalize)
d["en"] = d.en_new.map(normalize).str.replace(PREFIX, "", regex=True)
v1 = (
    pd.read_parquet("data/interim/analyzed.parquet")
    .set_index("id")
    .loc[d.id]
    .reset_index()
)
assert v1.ru.tolist() == d.ru.tolist()
assert (
    v1.en.tolist()
    == d.en_original.map(normalize).str.replace(PREFIX, "", regex=True).tolist()
)
print("verified", d.shape, flush=True)
d = score(d, compose_config().data)
for k in ["similarity_score", "semantic_truncation", "en"]:
    d["old_" + k] = v1[k].to_numpy()
d.to_parquet(out / "scored.parquet", index=False)
