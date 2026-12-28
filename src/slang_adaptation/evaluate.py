"""Offline baseline and LoRA comparison on a selected parallel split."""

import argparse
import json
from hashlib import sha256
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import pandas as pd
import torch
from safetensors import safe_open

from . import hymt
from .config import compose_config


def check_adapter(base, checkpoint, cfg):
    for name in (
        "config.json",
        "generation_config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "chat_template.jinja",
        "model.safetensors",
    ):
        if not (base / name).is_file():
            raise FileNotFoundError(base / name)
    meta = json.loads((checkpoint / "adapter_config.json").read_text())
    if (
        json.loads((base / "config.json").read_text())["model_type"]
        != "hunyuan_v1_dense"
        or meta.get("base_model_name_or_path") != cfg.name
        or meta.get("peft_type") != "LORA"
        or meta.get("task_type") != "CAUSAL_LM"
        or meta.get("revision") not in (None, cfg.revision)
    ):
        raise ValueError("Несовместимые HY-MT и LoRA")
    weights = checkpoint / "adapter_model.safetensors"
    with (
        safe_open(base / "model.safetensors", framework="pt", device="cpu") as model,
        safe_open(weights, framework="pt", device="cpu") as adapter,
    ):
        expected = set()
        for name in model.keys():  # noqa: SIM118 (safetensors.safe_open)
            if (
                not name.endswith(".weight")
                or name.split(".")[-2] not in meta["target_modules"]
            ):
                continue
            out_dim, in_dim = model.get_slice(name).get_shape()
            prefix = "base_model.model." + name.removesuffix(".weight")
            for tag, shape in (("A", [meta["r"], in_dim]), ("B", [out_dim, meta["r"]])):
                k = f"{prefix}.lora_{tag}.weight"
                if adapter.get_slice(k).get_shape() != shape:
                    raise ValueError(f"Несовместимый размер {k}")
                expected.add(k)
        if not expected or expected != set(adapter.keys()):
            raise ValueError("Неполный или несовместимый адаптер")
    return sha256(weights.read_bytes()).hexdigest()


def read_split(data, split):
    path = data / f"{split}.parquet"
    meta = json.loads((data / "manifest.json").read_text())["splits"][split]
    if sha256(path.read_bytes()).hexdigest() != meta["sha256"]:
        raise ValueError(f"Неверная контрольная сумма {path}")
    df = pd.read_parquet(path, columns=["id", "source", "en", "ru"])
    if (
        df.empty
        or len(df) != meta["rows"]
        or not df.id.is_unique
        or df.isna().any().any()
        or any(df[c].str.strip().eq("").any() for c in df)
    ):
        raise ValueError(f"Проверьте строки и ID {path}")
    return df, meta["sha256"]


def score(df, metrics):
    from sacrebleu.metrics import BLEU, CHRF

    scorers = {"bleu": BLEU(), "chrfpp": CHRF(word_order=2)}
    rows = []
    for source, d in [("all", df), *df.groupby("source")]:
        for label in ("baseline", "lora"):
            row = {"source": source, "n": len(d), "variant": label}
            for name in metrics:
                scorer = scorers[name]
                row[name] = scorer.corpus_score(
                    d[label].tolist(), [d.ru.tolist()]
                ).score
                row[name + "_signature"] = str(scorer.get_signature())
            rows.append(row)
    return pd.DataFrame(rows)


def export(work, df, settings):
    if (
        not df.id.is_unique
        or len(df) != settings["rows"]
        or df[["baseline", "lora"]].isna().any().any()
    ):
        raise ValueError("Неполный результат")
    scores = score(df, settings["metrics"])
    files = {
        "scores.csv": scores.to_csv(index=False).encode(),
        "translations.csv": df.to_csv(index=False).encode(),
        "settings.json": json.dumps(settings, ensure_ascii=False, indent=2).encode(),
    }
    archive = work / "evaluation.zip"
    tmp = work / "evaluation.partial"
    with ZipFile(tmp, "x", compression=ZIP_DEFLATED) as z:
        for name, b in files.items():
            z.writestr(name, b)
    with ZipFile(tmp) as z:
        if sorted(z.namelist()) != sorted(files) or any(
            z.read(k) != v for k, v in files.items()
        ):
            raise RuntimeError("Ошибка проверки ZIP")
    tmp.rename(archive)
    print(
        scores.drop(columns=[c for c in scores if c.endswith("_signature")]).to_string(
            index=False
        )
    )


def main():
    parser = argparse.ArgumentParser()
    for arg in ("data", "base", "checkpoint", "work"):
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--split", choices=["validation", "test"], required=True)
    parser.add_argument(
        "--metrics", nargs="+", choices=["bleu", "chrfpp"], required=True
    )
    parser.add_argument("--overrides", nargs="*", default=[])
    args = parser.parse_args()
    cfg = compose_config(*args.overrides).model
    if any(
        type(n) is not int or n < 1
        for n in (cfg.batch_size, cfg.num_beams, cfg.max_new_tokens)
    ):
        parser.error("Invalid batch size, beams or token limit")
    if not torch.cuda.device_count():
        parser.error("Включите GPU в Kaggle")
    df, data_hash = read_split(args.data, args.split)
    adapter_hash = check_adapter(args.base, args.checkpoint, cfg)
    settings = {
        k: cfg[k]
        for k in (
            "name",
            "revision",
            "seed",
            "instruction",
            "batch_size",
            "max_new_tokens",
            "num_beams",
            "precision",
        )
    }
    settings.update(
        split=args.split,
        rows=len(df),
        metrics=args.metrics,
        checkpoint=args.checkpoint.name,
        adapter_sha256=adapter_hash,
        split_sha256=data_hash,
        do_sample=False,
        gpus=torch.cuda.device_count(),
    )
    print(json.dumps(settings, ensure_ascii=False, indent=2), flush=True)
    if args.check:
        return
    from peft import PeftModel

    args.work.mkdir(exist_ok=False, parents=True)
    torch.manual_seed(cfg.seed)
    tok, model = hymt.load_base(args.base, 0, cfg.precision)
    df["baseline"] = hymt.parallel_predictions(model, tok, df, cfg, desc="HY-MT")
    model = PeftModel.from_pretrained(
        model, str(args.checkpoint), is_trainable=False, local_files_only=True
    )
    df["lora"] = hymt.parallel_predictions(model, tok, df, cfg, desc="HY-MT + LoRA")
    export(args.work, df, settings)


if __name__ == "__main__":
    main()
