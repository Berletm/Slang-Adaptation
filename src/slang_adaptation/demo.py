import argparse
import json
import math
from hashlib import file_digest
from pathlib import Path

import pandas as pd
import torch

from . import hymt
from .config import compose_config
from .evaluate import check_adapter

BASE = "07736f560253d8c991616060fb2d855420957c268fa7d32fa8593df2f83b21ab"


def generate(model, tok, texts, cfg, beams):
    result = {}
    for num in (1, beams):
        cfg.num_beams = num
        answers = list(
            hymt.translate(
                model, tok, texts, cfg, show_progress=False, require_eos=True
            )
        )
        if len(answers) != len(texts) or not all(s.strip() for s in answers):
            raise RuntimeError("Неполная генерация")
        result[num] = answers
    return result


def main():
    parser = argparse.ArgumentParser()
    for arg in ("base", "checkpoint", "input", "output"):
        parser.add_argument("--" + arg, required=True, type=Path)
    parser.add_argument("--overrides", nargs="*")
    args = parser.parse_args()
    cfg = compose_config(*args.overrides).model
    rows = pd.read_csv(args.input, keep_default_na=False, dtype=str)
    if (
        list(rows) != ["title", "en"]
        or rows.empty
        or not rows.en.str.strip().ne("").all()
    ):
        parser.error("Нужны непустые фразы с колонками title, en")
    if not torch.cuda.is_available():
        parser.error("Включите GPU в Kaggle")
    adapter_sha256 = check_adapter(args.base, args.checkpoint, cfg)
    adapter_name = args.checkpoint.name or args.checkpoint.resolve().name
    with (args.base / "model.safetensors").open("rb") as f:
        if file_digest(f, "sha256").hexdigest() != BASE:
            parser.error("Проверьте ревизию локальной HY-MT")
    beams = cfg.num_beams
    if (
        any(
            type(n) is not int or n < 1
            for n in (cfg.max_new_tokens, cfg.batch_size, beams)
        )
        or beams < 2
        or type(cfg.no_repeat_ngram_size) is not int
        or cfg.no_repeat_ngram_size < 0
        or not math.isfinite(cfg.repetition_penalty)
        or cfg.repetition_penalty <= 0
    ):
        parser.error("Проверьте настройки декодирования")
    from peft import PeftModel

    torch.manual_seed(cfg.seed)
    print(
        torch.cuda.get_device_name(0),
        f"· HY-MT1.5-1.8B · FP16 · LoRA {adapter_name}",
        flush=True,
    )
    tok, base = hymt.load_base(args.base, 0)
    base.generation_config.repetition_penalty = cfg.repetition_penalty
    base.generation_config.no_repeat_ngram_size = cfg.no_repeat_ngram_size
    texts = rows.en.tolist()
    for title, text in zip(rows.title, texts, strict=True):
        tokens = tok(
            hymt.prompt(tok, text, cfg), add_special_tokens=False, truncation=False
        ).input_ids
        if len(tokens) + cfg.max_new_tokens > base.config.max_position_embeddings:
            parser.error(
                f"{title} — запрос и резерв для ответа превышают контекст модели"
            )
        print(f"{title} · вход {len(tokens)} токенов", flush=True)
    original = generate(base, tok, texts, cfg, beams)
    model = PeftModel.from_pretrained(
        base, str(args.checkpoint), is_trainable=False, local_files_only=True
    )
    adapted = generate(model, tok, texts, cfg, beams)
    result = pd.concat(
        [
            rows.assign(num_beams=n, baseline=original[n], lora=adapted[n])
            for n in (1, beams)
        ]
    )
    settings = {
        k: cfg[k]
        for k in (
            "name",
            "revision",
            "seed",
            "instruction",
            "batch_size",
            "max_new_tokens",
            "repetition_penalty",
            "no_repeat_ngram_size",
        )
    }
    settings.update(
        num_beams=[1, beams],
        do_sample=False,
        precision="fp16",
        adapter_name=adapter_name,
        adapter_sha256=adapter_sha256,
    )
    args.output.mkdir()
    result.to_csv(args.output / "translations.csv", index=False)
    (args.output / "settings.json").write_text(
        json.dumps(settings, ensure_ascii=False, indent=2)
    )


if __name__ == "__main__":
    main()
