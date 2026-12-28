"""Build E03 offline from parallel-v3 and the original local E01 splits."""

import json
from hashlib import sha256
from zipfile import ZIP_DEFLATED, ZipFile

import pandas as pd
from networkx.utils import UnionFind
from transformers import AutoTokenizer

from slang_adaptation import hymt
from slang_adaptation.config import ROOT, compose_config
from slang_adaptation.data.normalization import key, normalize

COLS = ["id", "source", "en", "ru"]
OUT = ROOT / "data/e03"


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def keys(row):
    return (
        ("id", row.id),
        ("en", key(normalize(row.en))),
        ("ru", key(normalize(row.ru))),
    )


def main():
    cfg = compose_config("data.subtitle_weight=1")
    journal = json.loads((ROOT / "reports/statistics/manifest.json").read_text())
    original = {}
    for split in ("train", "validation", "test"):
        path = ROOT / f"data/processed/{split}.parquet"
        if digest(path) != journal["sha256"][str(path.relative_to(ROOT))]:
            raise ValueError(f"Changed E01 split: {path}")
        original[split] = pd.read_parquet(path, columns=COLS)
    for name in ("train", "validation"):
        pd.testing.assert_frame_equal(
            original[name].reset_index(drop=True),
            pd.read_parquet(ROOT / f"data/e01/{name}.parquet", columns=COLS),
        )
    val, test = original["validation"], original["test"]
    subs = original["train"].query("source == 'opensubtitles'")
    path = ROOT / "data/parallel-v3/parallel.csv"
    if (
        digest(path)
        != json.loads(path.with_name("stats.json").read_text())["sha256"][path.name]
    ):
        raise ValueError("Unexpected parallel-v3 digest")
    new = pd.read_csv(path, keep_default_na=False, dtype=str)[COLS]
    # Keep the original text. Normalization is for matching only.
    candidate = pd.concat([subs, new], ignore_index=True)
    groups = UnionFind()
    for frame in (val, test, candidate):
        for row in frame.itertuples():
            groups.union(*keys(row))
    held = {}
    for split, frame in (("validation", val), ("test", test)):
        for row in frame.itertuples():
            group = groups[("id", row.id)]
            if held.setdefault(group, split) != split:
                raise ValueError("Group links both frozen splits")
    # Freeze the original holdout boundaries before replacing synthetic inputs.
    translations = new.set_index("id").en
    for core in (val, test):
        forum = core.source != "opensubtitles"
        core.loc[forum, "en"] = core.loc[forum, "id"].map(translations)
        if core.en.isna().any() or len(core) != 570:
            raise ValueError("Incomplete E01 core")
    reason = candidate.id.map(lambda i: held.get(groups[("id", i)], ""))
    train = candidate[reason == ""].copy()
    norm = train[["en", "ru"]].map(lambda s: key(normalize(s)))
    duplicate = norm.duplicated()
    reason.loc[train.index[duplicate]] = "duplicate"
    train = train[~duplicate].copy()
    tok = AutoTokenizer.from_pretrained(hymt.assets(cfg.model), local_files_only=True)

    def count_tokens(frame):
        return pd.Series(
            [len(ids) for ids, _ in hymt.encode_pairs(tok, frame, cfg.model)],
            index=frame.index,
        )

    sizes = count_tokens(train)
    over = sizes > cfg.model.max_length
    reason.loc[train.index[over]] = "over_limit"
    train = train[~over].copy()

    # Avoid evaluating E01 on its training data. Only sample singleton
    # components so that neither side of a pair can leak across splits.
    old_keys = {k for r in original["train"].itertuples() for k in keys(r)}
    single = ~train.id.map(lambda i: groups[("id", i)]).duplicated(keep=False)
    unseen = [old_keys.isdisjoint(keys(r)) for r in train.itertuples()]
    eligible = train.loc[single & pd.Series(unseen, index=train.index)]
    extra = eligible.sample(n=len(val) + len(test), random_state=cfg.seed)
    train = train.drop(extra.index)
    lengths = {"train": int(sizes.loc[train.index].max())}
    expanded = {}
    for name, core, added in (
        ("validation", val, extra.iloc[: len(val)]),
        ("test", test, extra.iloc[len(val) :]),
    ):
        frame = pd.concat([core, added[COLS]], ignore_index=True)
        if any(not old_keys.isdisjoint(keys(r)) for r in frame.itertuples()):
            raise ValueError(f"{name} overlaps E01 train")
        lengths[name] = int(count_tokens(frame).max())
        if lengths[name] > cfg.model.max_length:
            raise ValueError(f"{name} exceeds context")
        expanded[name] = frame
    val, test = expanded["validation"], expanded["test"]
    train["sample_weight"] = train.source.eq("opensubtitles").map(
        {True: float(cfg.data.subtitle_weight), False: 1.0}
    )
    parts = {"train": train, "validation": val, "test": test}
    seen = set()
    for frame in parts.values():
        tokens = {x for r in frame.itertuples() for x in keys(r)}
        if not frame.id.is_unique or tokens & seen or any(not v for _, v in tokens):
            raise ValueError("Missing or leaking data")
        seen.update(tokens)
    if sum(train.source == "opensubtitles") != len(subs):
        raise ValueError("Lost an original subtitle")
    OUT.mkdir(exist_ok=True)
    candidate.assign(reason=reason).loc[
        reason != "", ["id", "source", "reason"]
    ].to_csv(OUT / "excluded.csv", index=False)
    info = {
        "subtitle_weight": cfg.data.subtitle_weight,
        "dataset": "E03",
        "split_version": "expanded-v2",
        "seed": cfg.seed,
        "eligible_rows": len(eligible),
        "core_rows_per_split": 570,
        "max_length": cfg.model.max_length,
        "parallel_sha256": digest(path),
        "excluded": reason[reason != ""].value_counts().to_dict(),
        "splits": {},
    }
    for name, frame in parts.items():
        dest = OUT / f"{name}.parquet"
        frame.to_parquet(dest, index=False)
        pd.testing.assert_frame_equal(
            frame.reset_index(drop=True), pd.read_parquet(dest)
        )
        info["splits"][name] = {
            "rows": len(frame),
            "sources": frame.source.value_counts().to_dict(),
            "sha256": digest(dest),
            "max_tokens": lengths[name],
        }
    (OUT / "manifest.json").write_text(json.dumps(info, indent=2) + "\n")
    archive = ROOT / "dist/slang-adaptation-e03-data.zip"
    archive.parent.mkdir(exist_ok=True)
    with ZipFile(archive, "w", compression=ZIP_DEFLATED) as z:
        for name in ("train.parquet", "validation.parquet", "manifest.json"):
            z.write(OUT / name, name)
    print(info, archive)


if __name__ == "__main__":
    main()
