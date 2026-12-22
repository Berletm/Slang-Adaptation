"""Aggregate paired results from score.py. Private text exports stay under reports/."""

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from matplotlib.figure import Figure

from slang_adaptation.config import compose_config
from slang_adaptation.data.analysis import describe
from slang_adaptation.data.normalization import PREFIX
from slang_adaptation.data.quality import flag
from slang_adaptation.data.tokenization import tokenize

root = Path(__file__).parent
out = Path("reports/D02")
d = pd.read_parquet(out / "scored.parquet").reset_index(drop=True)
cfg = compose_config().data
v = pd.read_parquet("data/interim/analyzed.parquet").set_index("id")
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
    [v[v.source != "dvach_extended"].reset_index(), x], ignore_index=True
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
    (
        "no_old_artifacts",
        d[d.primary & ~d.old_flags.str.contains("llm_refusal|llm_artifact")],
    ),
    ("prior", d[d.primary & d.resumed]),
    ("after_resume", d[d.primary & ~d.resumed]),
    ("short", d[d.primary & (d.ru.str.len() < 100)]),
    ("medium", d[d.primary & d.ru.str.len().between(100, 299)]),
    ("long", d[d.primary & (d.ru.str.len() >= 300)]),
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
                sub.digits if metric == "digits" else slice(None), col
            ].sum()
    rows.append(r)
summary = pd.DataFrame(rows)
summary.to_csv(root / "summary.csv", index=False)
print(summary.round(4).to_string(index=False))
print(pd.crosstab(d.old_pass, d.new_pass), d.split.value_counts())
print("full", d.full.sum(), "ru", sum(d.ru_share >= 0.5))
assert d[["old_similarity_score", "similarity_score"]].notna().all().all()
d["masked"] = d.id.isin(pd.read_csv(out / "masked.csv").id)
loop_pattern = re.compile(r"(?i)\b(?:([a-z]+)[^a-z]+)(?:\1[^a-z]+){4,}\1\b")
d["new_loop"] = d.en.map(lambda s: bool(loop_pattern.search(s)))
d["changed_to_flagged"] = d.old_pass & ~d.new_pass
d["recovered"] = ~d.old_pass & d.new_pass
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
    "resumed",
    "new_loop",
    "masked",
    "changed_to_flagged",
    "recovered",
    "parts",
    "input_tokens",
    "output_tokens",
    "seconds",
]
d[cols].to_csv(out / "comparison.csv", index=False)
d.loc[
    (d.primary & ((d.delta <= -0.05) | (~d.new_digits & d.digits) | d.new_cyr))
    | d.new_loop
    | d.masked
    | d.changed_to_flagged
    | d.review.ne(""),
    cols,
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
    {"До": q.old_similarity_score, "D02": q.similarity_score},
    np.linspace(
        min(-0.2, q.old_similarity_score.min(), q.similarity_score.min()), 1.001, 61
    ),
)
plot(
    "delta",
    "Изменение близости к русскому оригиналу",
    "Δ LaBSE (D02 − исходный)",
    {"D02": q.delta},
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
        np.arange(0.5, vals.max() + 1.5)
        if k == "parts"
        else np.linspace(0, vals.max(), 81),
    )


def bars(name, title, unit, frame):
    fig = Figure(figsize=(8, 4.5), layout="constrained")
    ax = fig.subplots()
    for i, (label, values) in enumerate(frame.items()):
        width = 0.76 / len(frame.columns)
        positions = np.arange(len(frame)) + (i - (len(frame.columns) - 1) / 2) * width
        rects = ax.bar(
            positions,
            values,
            width,
            label=label,
            color=["#007878", "#c05b39", "#556495"][i],
        )
        ax.bar_label(
            rects,
            labels=[f"{v:.2f}" if v % 1 else str(int(v)) for v in values],
            padding=2,
            fontsize=9,
        )
    ax.set(title=title, ylabel=unit)
    ax.set_xticks(np.arange(len(frame)), frame.index)
    ax.margins(y=0.25)
    if len(frame.columns) > 1:
        ax.legend(ncols=len(frame.columns), loc="upper center")
    fig.savefig(root / (name + ".png"), dpi=140)
    index.append(name + ".png — " + title)


m = json.loads((root / "metrics.json").read_text())
cfg1, cfg2 = [
    yaml.safe_load((root.parent / k / "generation_config.yaml").read_text())
    for k in ("D01", "D02")
]
assert cfg1["model"] == cfg2["model"] and cfg1["thinking"] == cfg2["thinking"]
stages = pd.DataFrame(
    [m["smoke"], m["main"]], index=["Пробная порция", "Основная порция"]
)
assert sum(stages.rows) + m["resumed"] == m["total"]
assert (
    abs(
        (stages.seconds * stages.tokens_per_second).sum()
        - d.loc[~d.resumed, "output_tokens"].astype(int).sum()
    )
    < 1
)
for col, title, unit in [
    ("tokens_per_second", "Общая скорость двух GPU", "Выходные токены/с"),
    ("seconds", "Время этапа", "Секунды"),
    ("rows", "Обработанные строки", "Строки"),
]:
    bars("stage_" + col, title + " после возобновления", unit, stages[[col]])
bars(
    "memory",
    "Пиковая занятость памяти по замерам после возобновления",
    "MiB",
    pd.DataFrame(stages.peak_sampled_mib.tolist(), index=stages.index).add_prefix(
        "GPU "
    ),
)
bars(
    "status",
    "Результат D02 · 8000 строк",
    "Строки",
    pd.DataFrame(
        {
            "n": [
                m[k]
                for k in ["total", "resumed", "success", "failed", "flagged_for_review"]
            ]
        },
        index=["Всего", "Из журнала", "Успешно", "Ошибки", "На проверку"],
    ),
)
for k in ["seconds", "parts", "output_tokens", "input_tokens", "gpu"]:
    d[k] = pd.to_numeric(d[k])
d.groupby(["resumed", "gpu"]).agg(
    n=("id", "size"),
    output_tokens=("output_tokens", "sum"),
    input_tokens=("input_tokens", "sum"),
    median_s=("seconds", "median"),
    max_s=("seconds", "max"),
    parts=("parts", "sum"),
).to_csv(root / "performance.csv")
flags = (
    pd.DataFrame(
        {k: d[k + "_flags"].str.get_dummies(sep="|").sum() for k in ["old", "new"]}
    )
    .fillna(0)
    .astype(int)
)
flags = flags.drop(index="", errors="ignore")
flags.to_csv(root / "flags.csv")
print(flags)
print(
    "loops",
    d.new_loop.sum(),
    "recovered",
    d.recovered.sum(),
    "lost",
    d.changed_to_flagged.sum(),
)
fig = Figure(figsize=(9, 6), layout="constrained")
ax = fig.subplots()
for i, k in enumerate(["old", "new"]):
    b = ax.barh(
        np.arange(len(flags)) + (i - 0.5) * 0.4,
        flags[k],
        0.38,
        label=["До", "D02"][i],
        color=["#cc5d32", "#007878"][i],
    )
    ax.bar_label(b, padding=2)
ax.set_yticks(range(len(flags)), flags.index)
ax.set(title="Флаги V1 · одна пара может иметь несколько флагов", xlabel="Число пар")
ax.margins(x=0.12)
ax.legend()
fig.savefig(root / "flags.png", dpi=140)
index.append("flags.png — Флаги качества")
v1 = pd.read_csv(root.parent / "D01/summary.csv").set_index("group")
v2 = summary.set_index("group")
keys = ["full_ru", "slang_full_ru", "train_full_ru", "outside_v1"]
bars(
    "paired",
    "Средняя парная разница LaBSE · разные корпуса",
    "Δ LaBSE",
    pd.DataFrame(
        {"D01": v1.loc[keys, "delta"].values, "D02": v2.loc[keys, "delta"].values},
        index=["Без усечения¹", "С матом¹", "Train¹", "Вне V1"],
    ),
)
index.append(
    "¹ Кириллица ≥50% среди букв RU/EN, обе оценки без усечения. С матом — срабатывание словаря проекта."
)
quality = pd.DataFrame(
    {
        name: [
            100 * d[key + "_pass"].mean(),
            100 * d.loc[d.digits, key + "_digits"].mean(),
            100 * d.loc[d.split.eq("train"), key + "_pass"].mean(),
        ]
        for key, name in [("old", "До"), ("new", "D02")]
    },
    index=["Без флагов V1", "Совпадение чисел", "Без флагов · train"],
)
bars(
    "quality", "Парные сравнения · числа только для строк с числами", "Доля, %", quality
)
bars(
    "by_gpu",
    "Распределение успешных переводов",
    "Строки",
    pd.crosstab(d.gpu, d.resumed).rename(
        index={0: "GPU 0", 1: "GPU 1"},
        columns={False: "Продолжение", True: "Первый журнал"},
    ),
)
spot = pd.read_csv(root / "spot_check.csv")
bars(
    "spot",
    "Выбор между переводами · по 15 примеров",
    "Примеры",
    pd.crosstab(spot.group, spot.preferred).rename(
        index={"lexicon": "Словарный маркер", "other": "Остальные"},
        columns={"?": "Неясно", "X": "Оба плохие", "D02": "Выбран D02"},
    ),
)
index.append(
    "Второй этап длится от начала smoke до конца main без загрузки. У первой сессии нет сводки времени и VRAM. Параметры модели и число слотов постоянны."
)
index.extend(
    [
        "marked.png — Английские маркеры брани по словарю",
        "masked.png — Маскировка звёздочками (регулярное выражение из style.py)",
    ]
)
(root / "index.txt").write_text("\n".join(index) + "\n")
