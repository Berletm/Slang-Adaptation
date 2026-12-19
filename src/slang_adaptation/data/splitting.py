import numpy as np
import pandas as pd
from networkx.utils import UnionFind


def split(x, cfg):
    groups = UnionFind()
    for a, b in zip(x.en_key, x.ru_key):
        groups.union(("en", a), ("ru", b))
    keys = [groups[("en", a)] for a in x.en_key]
    g = pd.Series(pd.factorize(pd.Series(keys))[0], index=x.index)
    sizes = pd.crosstab(g, x.source)
    rng = np.random.default_rng(cfg.seed)
    order = (
        sizes.sample(frac=1, random_state=cfg.seed)
        .sum(axis=1)
        .sort_values(ascending=False, kind="stable")
        .index
    )
    val, test = cfg.validation_fraction, cfg.test_fraction
    if not (val > 0 and test > 0 and val + test < 1 and cfg.subtitle_weight > 0):
        raise ValueError("Invalid split fractions or subtitle weight")
    target = np.outer([1 - val - test, val, test], sizes.sum().to_numpy())
    denominator = np.maximum(sizes.sum().to_numpy(), 1)
    assigned = {}
    for k, n in zip(order, sizes.loc[order].to_numpy()):
        costs = ((n * n - 2 * target * n) / denominator).sum(axis=1)
        j = rng.choice(np.flatnonzero(costs == costs.min()))
        target[j] -= n
        assigned[k] = j
    labels = g.map(assigned)
    parts = {}
    for j, name in enumerate(["train", "validation", "test"]):
        d = x[labels == j].copy()
        if not j:
            d["sample_weight"] = np.where(
                d.source == "opensubtitles", cfg.subtitle_weight, 1.0
            )
        parts[name] = d
    for col in ["en_key", "ru_key", "id"]:
        if sum(d[col].nunique() for d in parts.values()) != x[col].nunique():
            raise ValueError(f"Leakage: {col}")
    return parts


def balance(train):
    rows = []
    for w in [1, 2, 3]:
        totals = (
            train[["en_tokens", "ru_tokens"]]
            .assign(examples=1)
            .groupby(train.source)
            .sum()
        )
        if "opensubtitles" in totals.index:
            totals.loc["opensubtitles"] *= w
        rows.append((100 * totals / totals.sum()).assign(weight=w))
    return pd.concat(rows).reset_index()
