import re
from collections import Counter

import pandas as pd

from .normalization import key

OLD = [
    "i'm sorry",
    "i can't assist",
    "i cannot",
    "i apologize",
    "here is the translation",
    "sure",
    "user",
    "assistant",
    "translation",
    "translate",
    "translated",
    "text",
    "sorry",
    "apologize",
    "assist",
    "analyzing",
    "not even gonna try to understand what",
    ":",
]
LEX = {
    "en": r"\b(?:fuck\w*|shit\w*|bitch\w*|asshole\w*|damn)\b",
    "ru": r"\b(?:бля\w*|хуй\w*|ху[еяё]\w*|пизд\w*|еб[ау]\w*|сука|нахуй)\b",
}


def describe(df):
    x = df.copy()
    for lang, lexicon in LEX.items():
        s = x[lang]
        x[lang + "_key"] = s.map(key)
        x[lang + "_chars"] = s.str.len()
        x[lang + "_words"] = s.str.split().str.len()
        for name, pattern in {
            "latin": "[a-z]",
            "cyr": "[а-яё]",
            "digits": r"\d",
            "special": r"[^\w\s]",
        }.items():
            x[lang + "_" + name] = s.str.count(
                pattern, flags=re.IGNORECASE
            ) / s.str.len().clip(lower=1)
        x[lang + "_lexicon"] = s.str.count(lexicon, flags=re.IGNORECASE)
    x["ratio"] = x.en_chars / x.ru_chars.clip(lower=1)
    raw = x.en_raw + " " + x.ru_raw
    for name, pat in {
        "html": r"&(?:#\d+|\w+);",
        "url": r"https?://|www\.",
        "mask": r"\w\*+\w",
        "runs": r"(.)\1{4,}",
        "markup": r"<[^>]+>|>>\d+",
    }.items():
        x[name] = raw.map(lambda s, pattern=pat: bool(re.search(pattern, s)))
    x["legacy_keep"] = [
        not any(w in (e + " " + r).lower() for w in OLD)
        and not re.search("[а-яё]", e.lower())
        and len(e.strip()) > 20
        for e, r in zip(x.en_raw, x.ru_raw)
    ]
    return x


def overlaps(df, col):
    groups = {k: set(v.map(key)) for k, v in df.groupby("source")[col]}
    return pd.DataFrame(
        {a: {b: len(x & y) for b, y in groups.items()} for a, x in groups.items()}
    )


def frequent(df, lang, n=1):
    rows = []
    for source, d in df.groupby("source"):
        c = Counter()
        for text in d[lang]:
            words = re.findall(r"\w+", text.lower())
            c.update(" ".join(g) for g in zip(*(words[i:] for i in range(n))))
        rows.extend((source, t, k) for t, k in c.most_common(10))
    return pd.DataFrame(rows, columns=["source", "phrase", "count"])


def truncation(x):
    rows = []
    for source, d in x.groupby("source"):
        for limit in [64, 128, 164, 192, 256, 512]:
            row = {"source": source, "limit": limit}
            for lang in LEX:
                lengths = d[lang + "_tokens"]
                row[lang + "_percent"] = 100 * (lengths > limit).mean()
                row[lang + "_lost"] = (lengths - limit).clip(lower=0).sum()
            rows.append(row)
    return pd.DataFrame(rows)


def semantic_sample(x, cfg):
    z = x.assign(
        band=pd.cut(
            x.similarity_score,
            [-float("inf"), 0.3, 0.5, 0.7, 0.9, float("inf")],
            right=False,
        )
    )
    return pd.concat(
        [
            d.sample(min(cfg.sample_per_band, len(d)), random_state=cfg.seed)
            for _, d in z.groupby(["source", "band"], observed=True)
        ]
    )[["id", "source", "band", "en", "ru", "similarity_score"]]


def flag_counts(x):
    return (
        x.quality_flags.str.get_dummies(sep="|")
        .groupby(x.source)
        .sum()
        .T.rename(index={"": "unflagged"})
    )


def summary(x):
    columns = [l + "_" + u for l in LEX for u in ["chars", "words", "tokens"]]
    return (
        x.groupby("source")[columns]
        .describe(percentiles=[0.5, 0.75, 0.9, 0.95, 0.99])
        .T
    )
