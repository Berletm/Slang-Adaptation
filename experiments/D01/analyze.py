"""Aggregate paired results from score.py. Private text exports stay under reports/."""

import re
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from slang_adaptation.config import compose_config
from slang_adaptation.data.analysis import describe
from slang_adaptation.data.normalization import PREFIX
from slang_adaptation.data.quality import flag
from slang_adaptation.data.tokenization import tokenize

root = Path(__file__).parent
out = Path("reports/D01")
d = pd.read_parquet(out / "scored.parquet").reset_index(drop=True)
cfg = compose_config().data
v = pd.read_parquet("data/interim/analyzed.parquet").set_index("id")
d["split"] = "outside_v1"
for split in ["train", "validation", "test"]:
    part = pd.read_parquet(f"data/processed/{split}.parquet")
    d.loc[d.id.isin(part.id), "split"] = split
d["delta"] = d.similarity_score - d.old_similarity_score
d["full"] = ~(d.semantic_truncation | d.old_semantic_truncation)
d["ru_share"] = d.ru.str.count("[а-яёА-ЯЁ]") / d.ru.str.count("[а-яёА-ЯЁa-zA-Z]").clip(
    lower=1
)
d["primary"] = d.full & (d.ru_share >= 0.5)
d["old_flags"] = v.loc[d.id, "quality_flags"].to_numpy()
x = tokenize(
    describe(
        d.assign(
            en_raw=d.en_new,
            ru_raw=d.ru,
            is_synthetic=True,
            prefix_removed=d.en_new.str.match(PREFIX),
        )
    )
)
# Compare against the same other sources, in the original order.
joined = pd.concat(
    [v[v.source != "dvach_original"].reset_index(), x], ignore_index=True
)
joined = joined.set_index("id").loc[v.index.intersection(joined.id, sort=False)]
d["new_flags"] = flag(joined, cfg).loc[d.id, "quality_flags"].to_numpy()
d["slang"] = x.ru_lexicon.gt(0)


def nums(s):
    return sorted(re.findall(r"(?<!\w)\d+(?!\w)", s))


d["digits"] = d.ru.map(nums).map(bool)
for name, key in [("old", "old_en"), ("new", "en")]:
    d[name + "_digits"] = d.ru.map(nums) == d[key].map(nums)
    d[name + "_low"] = (
        d["old_similarity_score" if name == "old" else "similarity_score"]
        < cfg.min_similarity
    )
    d[name + "_pass"] = d[name + "_flags"].eq("")
    d[name + "_cyr"] = d[key].str.contains("[а-яёА-ЯЁ]")
rows = []
for label, sub in [
    ("all", d),
    ("full_ru", d[d.primary]),
    ("slang_full_ru", d[d.primary & d.slang]),
    ("train", d[d.split == "train"]),
    ("train_full_ru", d[(d.split == "train") & d.primary]),
    ("outside_v1", d[d.split == "outside_v1"]),
]:
    r = {
        "group": label,
        "n": len(sub),
        "old": sub.old_similarity_score.mean(),
        "new": sub.similarity_score.mean(),
        "delta": sub.delta.mean(),
        "median_delta": sub.delta.median(),
        "higher": (sub.delta > 0).sum(),
        "equal": (sub.delta == 0).sum(),
        "up_05": (sub.delta >= 0.05).sum(),
        "down_05": (sub.delta <= -0.05).sum(),
        "numbers": sub.digits.sum(),
    }
    for key in ["old", "new"]:
        for metric in ["low", "pass", "cyr", "digits"]:
            col = key + "_" + metric
            r[col] = sub.loc[
                sub.digits if metric == "digits" else sub.index == sub.index, col
            ].sum()
    rows.append(r)
summary = pd.DataFrame(rows)
summary.to_csv(root / "summary.csv", index=False)
print(summary.round(4).to_string(index=False))
print(pd.crosstab(d.old_pass, d.new_pass), d.split.value_counts())
print("full", d.full.sum(), "ru", sum(d.ru_share >= 0.5))
print(d.loc[d.id.str.match("dvach_original:242[1234]"), ["ru_share", "output_tokens"]])
cols = [
    "id",
    "split",
    "ru",
    "en_original",
    "en_new",
    "old_similarity_score",
    "similarity_score",
    "delta",
    "primary",
    "old_flags",
    "new_flags",
    "review",
    "gpu",
    "parts",
    "input_tokens",
    "output_tokens",
    "seconds",
]
d[cols].to_csv(out / "comparison.csv", index=False)
d.loc[
    d.primary & ((d.delta <= -0.05) | (~d.new_digits & d.digits) | d.new_cyr), cols
].sort_values("delta").to_csv(out / "review.csv", index=False)
index = []


def plot(name, title, unit, arrays, bins=45):
    fig = Figure(figsize=(8, 4), layout="constrained")
    ax = fig.subplots()
    for (label, data), color in zip(
        arrays.items(), ["#cc5d32", "#007878"], strict=False
    ):
        ax.hist(data, bins=bins, histtype="step", linewidth=2, label=label, color=color)
    ax.set(title=title, xlabel=unit, ylabel="Число сообщений")
    if len(arrays) > 1:
        ax.legend()
    if name in ["seconds", "input_tokens", "output_tokens", "parts"]:
        ax.set_yscale("log")
    fig.savefig(root / (name + ".png"), dpi=140)
    index.append(name + ".png — " + title)


q = d[d.primary]
plot(
    "similarity",
    f"Полные пары с преобладанием кириллицы или паритетом · n={len(q)}",
    "LaBSE cosine",
    {"До": q.old_similarity_score, "D01": q.similarity_score},
    np.linspace(-0.2, 1, 61),
)
plot(
    "delta",
    "Изменение близости к русскому оригиналу",
    "Δ LaBSE (D01 − исходный)",
    {"D01": q.delta},
)
for k, title, unit in [
    ("seconds", "Время на сообщение", "Секунды"),
    ("input_tokens", "Токены на входе", "Токены"),
    ("output_tokens", "Токены на выходе", "Токены"),
    ("parts", "Части сообщения", "Количество частей"),
]:
    vals = d[k].astype(float)
    plot(
        k,
        title,
        unit,
        {f"GPU {int(float(g))}": vals.loc[b.index] for g, b in d.groupby("gpu")},
        np.arange(0.5, 8.5) if k == "parts" else np.linspace(0, vals.max(), 81),
    )
(root / "index.txt").write_text("\n".join(index) + "\n")
