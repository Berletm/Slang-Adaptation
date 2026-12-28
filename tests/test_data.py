import numpy as np
import pandas as pd
import pytest

from slang_adaptation.config import ROOT, compose_config
from slang_adaptation.data.analysis import describe, overlaps
from slang_adaptation.data.loading import load
from slang_adaptation.data.normalization import normalize
from slang_adaptation.data.quality import apply_review, flag
from slang_adaptation.data.semantic import vectors
from slang_adaptation.data.splitting import split

CFG = compose_config().data


def example():
    en = [
        "Sorry, but I can't assist with that.",
        "Are you sure?",
        "I'm sorry.",
        "Edit this text.",
        "U mad bro?",
        "U mad bro?",
        "U mad bro?",
    ]
    ru = [
        "Какой-то текст",
        "Ты уверен?",
        "Прости.",
        "Исправь этот текст.",
        "Один",
        "Два",
        "Три",
    ]
    d = pd.DataFrame(
        {
            "en": en,
            "ru": ru,
            "en_raw": en,
            "ru_raw": ru,
            "id": list("abcdefg"),
            "source": "a",
            "is_synthetic": True,
            "prefix_removed": False,
            "en_tokens": 5,
            "ru_tokens": 5,
            "similarity_score": 0.8,
            "semantic_truncation": False,
        }
    )
    return describe(d)


def test_quality():
    x = flag(example(), CFG)
    assert "llm_refusal" in x.quality_flags[0]
    assert list(x.quality_flags[1:4]) == [""] * 3
    assert x.quality_flags[4:].str.contains("repeated_translation").all()
    assert normalize("  Test&#47;  Text\t") == "Test/ Text"


def test_review(tmp_path):
    path = tmp_path / "review.csv"
    d = example()
    assert len(apply_review(d, path, CFG)) == 3
    old = pd.read_csv(path)
    old.loc[old.id == "e", "review_status"] = "approved"
    old.to_csv(path, index=False)
    for _ in range(2):
        assert len(apply_review(d, path, CFG)) == 4
    old.loc[0, "id"] = "unknown"
    old.to_csv(path, index=False)
    with pytest.raises(ValueError):
        apply_review(d, path, CFG)


def test_groups():
    x = pd.DataFrame(
        {
            "id": range(100),
            "en_key": list(range(100)),
            "ru_key": list(range(100)),
            "source": ["opensubtitles", "dvach_extended"] * 50,
        }
    )
    x.loc[1, "en_key"] = 0
    x.loc[2, "ru_key"] = 1
    parts = split(x, CFG)
    assert sum(len(d) for d in parts.values()) == 100
    assert any({0, 1, 2} <= set(d.id) for d in parts.values())
    assert set(parts["train"].sample_weight) == {1, 2}
    for name, d in parts.items():
        assert ("sample_weight" in d) == (name == "train")
        assert d.equals(split(x, CFG)[name])


def test_vectors(tmp_path):
    class Encoder:
        max_seq_length = 3
        calls = 0

        def tokenizer(self, part, **kwargs):
            return {"input_ids": part}

        def encode(self, part, **kwargs):
            self.calls += 1
            return np.ones((len(part), 2))

    model = Encoder()
    for _ in range(2):
        data = vectors(["a", "long", "a"], model, tmp_path / "db", 1)
        assert len(data) == 2 and data["long"][1] and not data["a"][1]
    assert model.calls == 1


@pytest.mark.skipif(
    not (ROOT / "data/raw/translated.csv").exists(), reason="Local CSVs required"
)
def test_snapshot():
    x = describe(load())
    assert len(x) == 14994 and x.id.is_unique
    assert x.groupby("source").size().tolist() == [8000, 3000, 3994]
    assert x[x.is_synthetic].groupby("source").legacy_keep.sum().tolist() == [
        6282,
        2234,
    ]
    assert overlaps(x, "ru_raw").iloc[0, 1] == 15
    assert not x.duplicated(["en_raw", "ru_raw"]).any()
    assert (
        x.en_raw.str.lower()
        .isin(
            [
                "i'm sorry, but i can't assist with that.",
                "i'm sorry, but i can't assist with that request.",
                "sorry, but i can't assist with that.",
            ]
        )
        .sum()
        == 91
    )


def test_thresholds_and_manual_corrections(tmp_path, monkeypatch):
    from slang_adaptation.data import semantic, tokenization

    d = example()
    d.loc[1, "similarity_score"] = 0.49
    d.loc[2, "ru_tokens"] = 257
    d.loc[3, "semantic_truncation"] = True
    path = tmp_path / "review.csv"
    assert apply_review(d, path, CFG).empty
    old = pd.read_csv(path, keep_default_na=False)
    old.loc[1, ["review_status", "corrected_en"]] = ["corrected", "Really?"]
    old.to_csv(path, index=False)
    monkeypatch.setattr(tokenization, "tokenize", lambda x: x.assign(en_tokens=3))
    monkeypatch.setattr(
        semantic, "score", lambda x, cfg: x.assign(similarity_score=0.9)
    )
    clean = apply_review(d, path, CFG)
    assert clean.en.tolist() == ["Really?"]
    assert clean.en_tokens.tolist() == [3]
    assert clean.en_raw.tolist() == ["Are you sure?"]


def test_marian_target():
    from slang_adaptation.config import MARIAN
    from slang_adaptation.data.tokenization import local_model, tokenize

    if not (ROOT / ".cache/revisions.json").exists():
        pytest.skip("Local models required")
    from transformers import MarianTokenizer

    tok = MarianTokenizer.from_pretrained(local_model(MARIAN))
    x = tokenize(example())
    assert x.ru_tokens.tolist() == [len(tok(text_target=s).input_ids) for s in x.ru]
    assert x.en_tokens.tolist() == [len(tok(s).input_ids) for s in x.en]


def test_processed_integrity():
    base = ROOT / "data"
    if not (base / "processed/test.parquet").exists():
        pytest.skip("Run notebooks first")
    parts = {
        k: pd.read_parquet(base / f"processed/{k}.parquet")
        for k in ("train", "validation", "test")
    }
    x = pd.concat(parts.values())
    clean = pd.read_parquet(base / "processed/clean.parquet")
    raw = pd.read_parquet(base / "interim/analyzed.parquet")
    review = pd.read_csv(base / "review/suspicious_pairs.csv")
    assert set(clean.id) == set(x.id) and x.id.is_unique
    assert set(x.id) | set(review.id) == set(raw.id)
    assert not set(x.id) & set(
        review.loc[review.review_status.isin(["pending", "rejected"]), "id"]
    )
    for col in ("en_key", "ru_key"):
        assert x[col].nunique() == sum(d[col].nunique() for d in parts.values())
    assert not x.duplicated(["en_key", "ru_key"]).any()


def test_hydra_overrides():
    cfg = compose_config("seed=17", "data.subtitle_weight=3", "model.lora.rank=8")
    assert cfg.data.seed == cfg.model.seed == 17
    assert cfg.data.subtitle_weight == 3
    assert cfg.model.lora.rank == 8
    assert compose_config().model.lora.rank == 16


def test_final_split_manifest():
    import json
    from hashlib import sha256

    root = ROOT / "data/e03"
    manifest = json.loads((root / "manifest.json").read_text())
    sizes = {"train": 25759, "validation": 1140, "test": 1140}
    assert {k: v["rows"] for k, v in manifest["splits"].items()} == sizes
    for name in sizes:
        path = root / f"{name}.parquet"
        if path.exists():
            assert sha256(path.read_bytes()).hexdigest() == manifest["splits"][name]["sha256"]
