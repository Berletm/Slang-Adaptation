"""Compare a selected E01 checkpoint against saved validation predictions."""

import sys
from hashlib import sha256
from pathlib import Path

import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from . import hymt
from .config import ROOT, compose_config


def scores(df, labels):
    from sacrebleu.metrics import BLEU, CHRF

    rows = []
    for name, group in [("all", df), *df.groupby("source")]:
        for label in labels:
            pred = group[label].tolist()
            ref = [group.ru.tolist()]
            rows.append(
                {
                    "source": name,
                    "n": len(group),
                    "checkpoint": label,
                    "bleu": BLEU().corpus_score(pred, ref).score,
                    "chrf_pp": CHRF(word_order=2).corpus_score(pred, ref).score,
                }
            )
    return pd.DataFrame(rows)


def main():
    from peft import PeftModel

    work = Path(sys.argv[1])
    cfg = compose_config(*sys.argv[2:]).model
    folder = cfg.checkpoint
    if folder not in cfg.adapter_sha256:
        raise ValueError(f"Unknown checkpoint: {folder}")
    adapter = ROOT / "checkpoints" / folder
    if (
        sha256((adapter / "adapter_model.safetensors").read_bytes()).hexdigest()
        != cfg.adapter_sha256[folder]
    ):
        raise ValueError(f"Invalid checkpoint: {folder}")
    epoch = 5 if folder == "best" else int(folder.rsplit("-", 1)[1])
    selected = f"epoch_{epoch:02d}"
    labels = {"baseline": 0, "epoch_05": 5, selected: epoch}
    print("Selected", folder, flush=True)
    df = pd.read_parquet(ROOT / "validation.parquet")
    if not torch.cuda.is_available():
        raise RuntimeError("Enable GPU")
    print(torch.cuda.get_device_name(0), cfg.name, cfg.revision, len(df), flush=True)
    tok = AutoTokenizer.from_pretrained(cfg.name, revision=cfg.revision)
    base = AutoModelForCausalLM.from_pretrained(
        cfg.name, revision=cfg.revision, dtype=torch.float16, device_map={"": 0}
    )
    model = PeftModel.from_pretrained(base, str(adapter), is_trainable=False)
    # Recreate validation's rank-strided batches on one GPU, preserving source order.
    result = [""] * len(df)
    for rank in range(cfg.world_size):
        subset = df.en.iloc[rank :: cfg.world_size].tolist()
        result[rank :: cfg.world_size] = list(
            hymt.translate(
                model,
                tok,
                subset,
                cfg,
                desc=f"Epoch {epoch} · {rank + 1}/{cfg.world_size}",
            )
        )
    df[selected] = result
    work.mkdir(parents=True, exist_ok=True)
    pd.concat(
        [
            hymt.translation_rows(
                df,
                df[label],
                cfg,
                epoch,
                "20261219-133448-180232" if epoch else "baseline",
            )
            for label, epoch in labels.items()
        ],
        ignore_index=True,
    ).to_csv(work / "E01_comparison.csv", index=False)
    report = scores(df, labels)
    report.to_csv(work / "E01_scores.csv", index=False)
    print(report.to_string(index=False))


if __name__ == "__main__":
    main()
