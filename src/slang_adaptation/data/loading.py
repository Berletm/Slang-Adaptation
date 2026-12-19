import pandas as pd

from ..config import ROOT, SOURCES
from .normalization import PREFIX, normalize


def load(raw=ROOT / "data/raw"):
    frames = []
    for source, name in SOURCES.items():
        synthetic = source != "opensubtitles"
        en, ru = ("translation", "text") if synthetic else ("english", "non_english")
        df = pd.read_csv(raw / name, dtype=str, keep_default_na=False)
        x = df[[en, ru]].copy()
        x.columns = ["en_raw", "ru_raw"]
        x["source_row"] = range(1, len(x) + 1)
        x["source"] = source
        x["id"] = source + ":" + x.source_row.astype(str)
        x["is_synthetic"] = synthetic
        for lang in ["en", "ru"]:
            x[lang] = x[lang + "_raw"].map(normalize)
        x["prefix_removed"] = False
        if synthetic:
            x["prefix_removed"] = x.en.str.match(PREFIX)
            x["en"] = x.en.str.replace(PREFIX, "", regex=True)
        frames.append(x)
    return pd.concat(frames, ignore_index=True)
