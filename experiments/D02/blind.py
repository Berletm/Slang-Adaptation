"""Exploratory blind spot check: 30 short, distinct training texts."""

import random
import sys
import zipfile
from pathlib import Path

import pandas as pd

from slang_adaptation.data.analysis import LEX
from slang_adaptation.data.normalization import normalize

rng = random.Random(42)
train = pd.read_parquet("data/processed/train.parquet")
with zipfile.ZipFile(Path(sys.argv[1]).expanduser()) as z:
    a = pd.read_csv(z.open("translations.csv"), keep_default_na=False)
a = a[
    a.id.isin(train.id) & a.ru.str.len().between(35, 120) & a.en_new.ne("")
].drop_duplicates("ru")
mask = a.ru.str.contains(LEX["ru"], case=False)
rows = []
for label, sub in [("lexicon", a[mask]), ("other", a[~mask])]:
    for r in rng.sample(list(sub.itertuples()), 15):
        new_first = rng.choice([True, False])
        first, second = (
            (r.en_new, r.en_original) if new_first else (r.en_original, r.en_new)
        )
        rows.append(
            (
                r.id,
                label,
                normalize(r.ru),
                normalize(first),
                normalize(second),
                "A" if new_first else "B",
            )
        )
frame = pd.DataFrame(rows, columns=["id", "group", "ru", "A", "B", "new"])
frame.to_csv("reports/D02/blind_key.csv", index=False)
for i, r in frame.iterrows():
    print(i + 1, r.ru, r.A, r.B, sep=" | ")
# Judged on source meaning with columns shuffled, before inspecting the mapping.
# X: neither usable, ?: ambiguous without context. Preference is not approval.
frame["pick"] = [
    "A",
    "A",
    "B",
    "A",
    "B",
    "B",
    "A",
    "X",
    "X",
    "B",
    "B",
    "A",
    "A",
    "B",
    "A",
    "A",
    "B",
    "B",
    "A",
    "A",
    "A",
    "A",
    "B",
    "A",
    "A",
    "A",
    "B",
    "?",
    "X",
    "B",
]
frame["preferred"] = frame.pick.where(
    frame.pick.isin(["X", "?"]),
    frame.pick.eq(frame.new).map({True: "D02", False: "old"}),
)
frame.to_csv("reports/D02/blind_review.csv", index=False)
frame[["id", "group", "new", "pick", "preferred"]].to_csv(
    Path(__file__).with_name("spot_check.csv"), index=False
)
print(pd.crosstab(frame.group, frame.preferred))
