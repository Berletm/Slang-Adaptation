import hashlib
import sqlite3
from pathlib import Path

import numpy as np
from tqdm import tqdm

from ..config import LABSE, ROOT
from .tokenization import local_model


def vectors(texts, model, path, batch):
    import torch

    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path)
    try:
        db.execute(
            "CREATE TABLE IF NOT EXISTS embeddings (id TEXT PRIMARY KEY, vec BLOB, cut INTEGER)"
        )
        keys = {s: hashlib.sha256(s.encode()).hexdigest() for s in texts}
        cached = {
            k: (np.frombuffer(v, dtype=np.float32), bool(c))
            for k, v, c in db.execute("SELECT * FROM embeddings")
        }
        missing = sorted((s for s, k in keys.items() if k not in cached), key=len)
        if not missing:
            print(f"LaBSE: все {len(keys)} текстов найдены в кеше")
        for start in tqdm(
            range(0, len(missing), 256), desc="LaBSE", disable=not missing
        ):
            part = missing[start : start + 256]
            lengths = model.tokenizer(part, truncation=False, verbose=False)[
                "input_ids"
            ]
            while True:
                try:
                    vecs = model.encode(
                        part,
                        batch_size=batch,
                        normalize_embeddings=True,
                        show_progress_bar=False,
                    )
                    break
                except torch.cuda.OutOfMemoryError:
                    if batch == 1:
                        raise
                    batch = max(1, batch // 2)
                    torch.cuda.empty_cache()
            with db:
                for s, ids, v in zip(part, lengths, vecs, strict=True):
                    cut = len(ids) > model.max_seq_length
                    v = np.asarray(v, dtype=np.float32)
                    cached[keys[s]] = v, cut
                    db.execute(
                        "INSERT OR REPLACE INTO embeddings VALUES(?,?,?)",
                        (keys[s], v.tobytes(), int(cut)),
                    )
        return {s: cached[k] for s, k in keys.items()}
    finally:
        db.close()


def score(df, cfg):
    import torch
    from sentence_transformers import SentenceTransformer

    path = local_model(LABSE)
    gpu = torch.cuda.is_available()
    if not gpu:
        torch.set_num_threads(min(8, torch.get_num_threads()))
    model = SentenceTransformer(
        path, device="cuda" if gpu else "cpu", local_files_only=True
    )
    data = vectors(
        dict.fromkeys([*df.en, *df.ru]),
        model,
        ROOT / "data/interim/embeddings" / (Path(path).name + ".sqlite"),
        cfg.gpu_batch if gpu else cfg.cpu_batch,
    )
    x = df.copy()
    x["similarity_score"] = [
        float(np.dot(data[e][0], data[r][0])) for e, r in zip(x.en, x.ru)
    ]
    x["semantic_truncation"] = [data[e][1] or data[r][1] for e, r in zip(x.en, x.ru)]
    return x
