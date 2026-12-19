import matplotlib.pyplot as plt
import seaborn as sns

from ..config import ROOT
from .analysis import overlaps


def save(fig, name):
    folder = ROOT / "reports/figures"
    folder.mkdir(exist_ok=True, parents=True)
    fig.tight_layout()
    fig.savefig(folder / f"{name}.png", dpi=140, bbox_inches="tight")
    plt.show()
    plt.close(fig)


def lengths(x, unit):
    sns.set_theme(style="whitegrid", palette="colorblind")
    fig, axes = plt.subplots(2, 2, figsize=(13, 7))
    for i, lang in enumerate(("en", "ru")):
        field = f"{lang}_{unit}"
        sns.histplot(
            data=x,
            x=field,
            hue="source",
            log_scale=True,
            element="step",
            bins=45,
            ax=axes[0, i],
        )
        sns.boxplot(data=x, x=field, y="source", ax=axes[1, i], showfliers=False)
    fig.suptitle("Распределение длин EN и RU · логарифмическая шкала сверху")
    save(fig, unit)


def relationships(x):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    sns.scatterplot(
        data=x, x="en_chars", y="ru_chars", hue="source", alpha=0.22, s=10, ax=axes[0]
    )
    axes[0].set(xscale="log", yscale="log", title="Длины в символах")
    sns.histplot(
        data=x,
        x="ratio",
        hue="source",
        bins=70,
        element="step",
        log_scale=True,
        ax=axes[1],
    )
    axes[1].set_title("Отношение длин EN / RU")
    save(fig, "ratio")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for lang, ax in zip(["en_raw", "ru_raw"], axes):
        sns.heatmap(
            overlaps(x, lang), annot=True, fmt="d", cmap="Blues", ax=ax, cbar=False
        )
        ax.set_title(lang)
    save(fig, "overlap")


def semantic(x):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    sns.histplot(
        data=x, x="similarity_score", bins=60, hue="source", element="step", ax=axes[0]
    )
    axes[0].set_title("Сходство по LaBSE")
    sns.scatterplot(
        data=x,
        x="ru_tokens",
        y="similarity_score",
        hue="source",
        s=9,
        alpha=0.25,
        ax=axes[1],
    )
    axes[1].set(xscale="log", title="Сходство и длина целевого текста")
    save(fig, "semantic")
