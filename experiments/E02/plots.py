"""Replot aggregate console measurements. No checkpoints or per-item data available."""

from pathlib import Path

import pandas as pd
from matplotlib.figure import Figure

root = Path(__file__).resolve().parent
old = pd.read_csv(root.parent / "E01/epochs.csv").set_index("epoch")
new = pd.read_csv(root / "epochs.csv").set_index("epoch")
assert list(new.index) == list(range(1, 9)) and not new.isna().any().any()
charts = {
    "loss": ("Потери на целевой токен", ["train_loss", "val_loss"]),
    "val_bleu": ("SacreBLEU на валидации", ["val_bleu"]),
    "relative_parameter_change": (
        "Изменение параметров LoRA за эпоху, %",
        ["relative_parameter_change"],
    ),
    "train_s": ("Время обучения за эпоху, с", ["train_s"]),
    "val_loss_s": ("Время расчёта validation loss, с", ["val_loss_s"]),
    "translation_s": ("Время перевода на валидации, с", ["translation_s"]),
}
index = []
for name, (title, columns) in charts.items():
    fig = Figure(figsize=(8, 4), layout="constrained")
    ax = fig.subplots()
    for data, label, colors in [
        (new, "E02", ["#006d77", "#ce5126"]),
        (old, "E01", ["#8995af", "#a25da5"]),
    ]:
        for col, color in zip(columns, colors, strict=False):
            if col not in data:
                continue
            y = data[col].dropna()
            if col == "relative_parameter_change":
                y = y * 100
            style = "o" if len(y) < len(data) else ("o-" if label == "E02" else ".--")
            ax.plot(
                y.index,
                y,
                style,
                color=color,
                label=label + (" · " + col if name == "loss" else ""),
            )
    ax.set(title=title, xlabel="Эпоха", xticks=range(1, 16 if columns[0] in old else 9))
    ax.grid(alpha=0.2)
    ax.legend()
    fig.savefig(root / (name + ".png"), dpi=140)
    index.append(f"{name}.png — {title}")
(root / "index.txt").write_text("\n".join(index) + "\n")
print(new.iloc[:, 4:].sum().sum(), new.iloc[5:, 4:].sum().sum())
