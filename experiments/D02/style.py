"""Surface indicators only. Missing English markers do not imply an error."""

import sys
import zipfile
from pathlib import Path

import pandas as pd
from matplotlib.figure import Figure

from slang_adaptation.data.analysis import LEX

root = Path(__file__).parent
with zipfile.ZipFile(Path(sys.argv[1]).expanduser()) as z:
    d = (
        pd.read_csv(z.open("translations.csv"), keep_default_na=False)
        .query("translation_status=='success'")
        .copy()
    )
d["marked"] = d.ru.str.contains(LEX["ru"], case=False)
mask = r"(?i)\bf\*{3}(?![\w*])|\b(?:f\*{1,3}(?:ck|k)?(?:ing|ed|er|ers|s)?|sh\*t|b\*tch|c\*nt|a\*{1,2}hole)\b"
for k in ["en_original", "en_new"]:
    d[k + "_masked"] = d[k].str.contains(mask)
    d[k + "_marker"] = d[k].str.contains(LEX["en"], case=False)
summary = []
for label, a in [
    ("all", d),
    ("ru_marker", d[d.marked]),
    ("no_ru_marker", d[~d.marked]),
]:
    for k in ["en_original", "en_new"]:
        summary.append(
            {
                "group": label,
                "version": k,
                "rows": len(a),
                "marked": a[k + "_marker"].sum(),
                "masked": a[k + "_masked"].sum(),
                "masked_no_input_star": (
                    a[k + "_masked"] & ~a.ru.str.contains("*", regex=False)
                ).sum(),
            }
        )
s = pd.DataFrame(summary)
print(s)
s.to_csv(root / "style.csv", index=False)
d[d.en_new_masked][["id", "ru", "en_original", "en_new"]].to_csv(
    "reports/D02/masked.csv", index=False
)
for col, title in [
    ("marked", "Английские слова из словаря проекта"),
    ("masked", "Маскировка английской брани звёздочками"),
]:
    fig = Figure(figsize=(8, 4), layout="constrained")
    ax = fig.subplots()
    for i, k in enumerate(["en_original", "en_new"]):
        values = s.loc[(s.version == k) & (s.group != "all"), col]
        b = ax.bar(
            [j + 0.35 * (i - 0.5) for j in [0, 1]],
            values,
            0.35,
            label=["До", "D02"][i],
            color=["#cc5d32", "#007878"][i],
        )
        ax.bar_label(b, padding=2)
    ax.set(title=title, ylabel="Число сообщений")
    ax.set_xticks([0, 1], ["С маркером RU", "Без маркера RU"])
    ax.margins(y=0.18)
    ax.legend()
    fig.savefig(root / (col + ".png"), dpi=140)
