import json

from huggingface_hub import snapshot_download

from ..config import MARIAN, ROOT


def local_model(name):
    revisions = json.loads((ROOT / ".cache/revisions.json").read_text())
    return snapshot_download(name, revision=revisions[name], local_files_only=True)


def tokenize(df):
    from transformers import MarianTokenizer

    tok = MarianTokenizer.from_pretrained(local_model(MARIAN))
    df = df.copy()
    for lang in ["en", "ru"]:
        args = {"text" if lang == "en" else "text_target": df[lang].tolist()}
        ids = tok(**args, truncation=False, padding=False, verbose=False)["input_ids"]
        df[lang + "_tokens"] = [len(row) for row in ids]
    return df
