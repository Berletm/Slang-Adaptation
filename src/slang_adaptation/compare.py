"""Compare a selected E01 checkpoint against saved validation predictions."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from . import hymt
from .config import compose_config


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


def read_inputs(data_path, adapter, cfg):
    path = data_path / "validation.parquet"
    if not path.is_file():
        raise FileNotFoundError(f"DATA_PATH: отсутствует {path}")
    columns = ["id", "source", "en", "ru", "baseline", "epoch_05"]
    df = pd.read_parquet(path)
    missing = set(columns) - set(df.columns)
    if missing:
        raise ValueError(
            f"DATA_PATH: отсутствуют колонки {sorted(missing)}. Используйте dist/e01-data/validation.parquet"
        )
    df = df[columns]
    if len(df) != 570 or not df.id.is_unique or df.isna().any().any():
        raise ValueError(
            "DATA_PATH: ожидается 570 строк E01 с уникальными id без пропусков"
        )
    if (
        sha256(df.to_csv(index=False, lineterminator="\n").encode()).hexdigest()
        != cfg.validation_sha256
    ):
        raise ValueError(
            "DATA_PATH: состав, порядок или сохранённые переводы отличаются от E01"
        )
    for name in ("adapter_config.json", "adapter_model.safetensors"):
        if not (adapter / name).is_file():
            raise FileNotFoundError(f"CHECKPOINT_PATH: отсутствует {adapter / name}")
    meta = json.loads((adapter / "adapter_config.json").read_text())
    if (
        meta.get("base_model_name_or_path") != cfg.name
        or meta.get("peft_type") != "LORA"
    ):
        raise ValueError(f"CHECKPOINT_PATH: требуется LoRA для {cfg.name}")
    digest = sha256((adapter / "adapter_model.safetensors").read_bytes()).hexdigest()
    folder = next((k for k, v in cfg.adapter_sha256.items() if v == digest), None)
    if not folder or (
        adapter.name.startswith("checkpoint-epoch-") and folder != adapter.name
    ):
        raise ValueError(
            "CHECKPOINT_PATH: проверьте веса и номер эпохи, ожидается адаптер E01"
        )
    return df, int(folder.rsplit("-", 1)[1])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-path", type=Path, required=True)
    parser.add_argument("--checkpoint-path", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    work = args.work
    adapter = args.checkpoint_path
    cfg = compose_config("model=e01").model
    df, epoch = read_inputs(args.data_path, adapter, cfg)
    selected = f"epoch_{epoch:02d}"
    labels = {"baseline": 0, "epoch_05": 5, selected: epoch}
    print(f"E01: {len(df)} пар, эпоха {epoch}, {adapter}", flush=True)
    if args.check:
        return
    from peft import PeftModel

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
