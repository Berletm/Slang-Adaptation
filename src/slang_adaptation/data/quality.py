import re

import pandas as pd

from .analysis import describe
from .normalization import normalize

REFUSAL = r"^(?:(?:i['’]m )?sorry[,!. ]+(?:but )?)?i (?:can['’]t|cannot|won['’]t) (?:assist|help with|provide|translate|fulfill|comply)"
ARTIFACT = r"^(?:sure[,! ]+)?here.{0,50}translat|^(?:as an ai|translation:|assistant:|user:|i apologize|i'm not even gonna try to understand)"
LOOP = re.compile(r"\b((?:\w+\W+){2,9}\w+)(?:\W+\1){2,}\b", re.IGNORECASE)


def flag(x, cfg):
    x = x.copy()
    count = x[x.is_synthetic].groupby("en_key").ru_key.nunique()
    flags = pd.DataFrame(
        {
            "empty_text": (x.en == "") | (x.ru == ""),
            "duplicate_pair": x.duplicated(["en_key", "ru_key"]),
            "llm_refusal": x.is_synthetic & x.en_key.str.contains(REFUSAL),
            "llm_artifact": x.is_synthetic
            & (x.prefix_removed | x.en_key.str.contains(ARTIFACT)),
            "suspicious_language": (x.en_cyr > 0) | (x.ru_cyr == 0) | (x.en_latin == 0),
            "length_mismatch": (x.ratio < 1 / cfg.length_ratio)
            | (x.ratio > cfg.length_ratio),
            "repeated_translation": x.is_synthetic
            & (x.en_key.map(count) >= cfg.repeats),
            "identical_sides": x.en_key == x.ru_key,
            "generation_loop": (x.en + " " + x.ru).map(lambda s: bool(LOOP.search(s))),
            "low_similarity": x.similarity_score < cfg.min_similarity,
            "semantic_truncation": x.semantic_truncation,
            "too_long": x[["en_tokens", "ru_tokens"]].max(axis=1) > cfg.max_tokens,
        },
        index=x.index,
    )
    if x.similarity_score.isna().any():
        raise ValueError("Missing LaBSE scores")
    x["quality_flags"] = ["|".join(flags.columns[row]) for row in flags.to_numpy()]
    return x


def apply_review(x, path, cfg):
    from .semantic import score
    from .tokenization import tokenize

    x = x.copy().set_index("id", drop=False)
    cols = ["review_status", "corrected_en", "corrected_ru", "review_comment"]
    x[cols] = ["pending", "", "", ""]
    if path.exists():
        old = pd.read_csv(path, keep_default_na=False, dtype=str).set_index("id")
        if (
            not old.index.is_unique
            or not old.index.isin(x.index).all()
            or not old.review_status.isin(
                ["pending", "approved", "rejected", "corrected"]
            ).all()
        ):
            raise ValueError("Unknown ID or review status")
        for col in ["en_raw", "ru_raw"]:
            if not old[col].eq(x.loc[old.index, col]).all():
                raise ValueError("Raw records changed. Check review IDs")
        x.loc[old.index, cols] = old[cols]
    edited = x.review_status == "corrected"
    if edited.any():
        part = x.loc[edited].copy()
        for lang in ["en", "ru"]:
            s = part["corrected_" + lang].map(normalize)
            part[lang] = s.where(s != "", part[lang])
        if (part[["corrected_en", "corrected_ru"]] == "").all(axis=1).any():
            raise ValueError("Missing corrected text")
        part["prefix_removed"] = False
        part = score(tokenize(describe(part)), cfg)
        x.loc[edited, part.columns] = part
    x = flag(x, cfg)
    review = (x.quality_flags != "") | (x.review_status != "pending")
    if path.exists():
        review |= x.index.isin(old.index)
    fields = [
        "id",
        "source",
        "en_raw",
        "ru_raw",
        "en",
        "ru",
        "quality_flags",
        "similarity_score",
        "en_tokens",
        "ru_tokens",
        *cols,
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    x.loc[review, fields].to_csv(tmp, index=False)
    tmp.replace(path)
    keep = ~review | x.review_status.isin(["approved", "corrected"])
    # Preserve the source IDs when manual approval produces identical pairs.
    x["origin_ids"] = x.groupby(["en_key", "ru_key"])["id"].transform("|".join)
    clean = x[keep].drop_duplicates(["en_key", "ru_key"]).copy()
    clean.loc[~review.loc[clean.index], "review_status"] = "unflagged"
    if (clean[["en", "ru"]] == "").any().any():
        raise ValueError("Cannot approve an empty pair")
    return clean.reset_index(drop=True)
