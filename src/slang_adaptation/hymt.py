"""HY-MT translation template, length audit and one-device LoRA feasibility check."""

import pandas as pd
import torch
from huggingface_hub import snapshot_download
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer


def assets(cfg, offline=True):
    return snapshot_download(
        cfg.name,
        revision=cfg.revision,
        local_files_only=offline,
        allow_patterns=[
            "config.json",
            "tokenizer*",
            "special_tokens_map.json",
            "chat_template*",
            "vocab*",
            "merges.txt",
        ],
    )


def prompt(tokenizer, text, cfg):
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": cfg.instruction + text}],
        add_generation_prompt=True,
        tokenize=False,
    )


def encode_pairs(tok, df, cfg):
    # Concatenate token IDs to keep the generation prefix identical at train and eval time.
    prefixes = tok(
        [prompt(tok, text, cfg) for text in df.en], add_special_tokens=False
    )["input_ids"]
    answers = tok(df.ru.tolist(), add_special_tokens=False)["input_ids"]
    for prefix, answer in zip(prefixes, answers, strict=True):
        answer.append(tok.eos_token_id)
        yield prefix + answer, [-100] * len(prefix) + answer


def audit(df, cfg, offline=True):
    path = assets(cfg, offline)
    tok = AutoTokenizer.from_pretrained(path)
    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(AutoConfig.from_pretrained(path))
    n = sum(p.numel() for p in model.parameters())
    adapter = sum(
        cfg.lora.rank * (m.in_features + m.out_features)
        for name, m in model.named_modules()
        if name.endswith(tuple(cfg.lora.targets))
    )
    if not adapter:
        raise ValueError("No matching attention projections")
    print(f"Base {n:,} parameters ({2 * n / 2**30:.3f} GiB FP16), LoRA {adapter:,}")
    rows = []
    for ids, labels in encode_pairs(tok, df, cfg):
        size = len(ids)
        prefix = labels.count(-100)
        rows.append((prefix, size - prefix, size, size > cfg.max_length))
    return df[["id", "source"]].join(
        pd.DataFrame(
            rows,
            index=df.index,
            columns=["prompt_tokens", "answer_tokens", "total_tokens", "over_limit"],
        )
    )


def attach(model, cfg):
    from peft import LoraConfig, get_peft_model

    model.config.use_cache = False
    model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    model = get_peft_model(
        model,
        LoraConfig(
            task_type="CAUSAL_LM",
            r=cfg.lora.rank,
            lora_alpha=cfg.lora.alpha,
            lora_dropout=cfg.lora.dropout,
            target_modules=list(cfg.lora.targets),
            bias="none",
        ),
    )
    if any("lora_" not in k for k, p in model.named_parameters() if p.requires_grad):
        raise RuntimeError("Base model is trainable")
    return model.train()


def batch(tok, pairs, length, device):
    inputs, labels = [], []
    for ids, targets in pairs:
        pad = length - len(ids)
        if pad < 0:
            raise ValueError("Example exceeds context budget")
        inputs.append(ids + [tok.pad_token_id] * pad)
        labels.append(targets + [-100] * pad)
    return {
        "input_ids": torch.tensor(inputs, device=device),
        "attention_mask": torch.tensor(
            [[1] * len(ids) + [0] * (length - len(ids)) for ids, _ in pairs],
            device=device,
        ),
        "labels": torch.tensor(labels, device=device),
    }


def smoke(df, cfg):
    """Measure a real update including optimizer states. No weights are saved."""
    if not torch.cuda.is_available():
        raise RuntimeError("Run on a CUDA device")
    device = torch.device("cuda:0")
    microbatch = cfg.batch_size
    torch.manual_seed(cfg.seed)
    torch.cuda.reset_peak_memory_stats(device)
    tok = AutoTokenizer.from_pretrained(cfg.name, revision=cfg.revision)
    pairs = sorted(
        (p for p in encode_pairs(tok, df, cfg) if len(p[0]) <= cfg.max_length),
        key=lambda p: -len(p[0]),
    )[:microbatch]
    if len(pairs) != microbatch:
        raise ValueError("Not enough examples")
    model = attach(
        AutoModelForCausalLM.from_pretrained(
            cfg.name, revision=cfg.revision, dtype=torch.float16, device_map={"": 0}
        ),
        cfg,
    )
    model.print_trainable_parameters()
    opt = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=cfg.learning_rate
    )
    scaler = torch.amp.GradScaler("cuda", init_scale=128.0)
    with torch.autocast("cuda", dtype=torch.float16):
        loss = model(**batch(tok, pairs, cfg.max_length, device)).loss
    if not torch.isfinite(loss):
        raise RuntimeError("Non-finite loss")
    scaler.scale(loss).backward()
    scaler.unscale_(opt)
    norm = torch.nn.utils.clip_grad_norm_(
        model.parameters(), 1.0, error_if_nonfinite=True
    )
    if not norm.item():
        raise RuntimeError("Zero gradients")
    scaler.step(opt)
    scaler.update()
    torch.cuda.synchronize(device)
    return {
        "gpu": torch.cuda.get_device_name(device),
        "batch": microbatch,
        "length": cfg.max_length,
        "loss": loss.item(),
        "peak_allocated_GiB": torch.cuda.max_memory_allocated(device) / 2**30,
        "peak_reserved_GiB": torch.cuda.max_memory_reserved(device) / 2**30,
        "total_GiB": torch.cuda.get_device_properties(device).total_memory / 2**30,
    }


@torch.inference_mode()
def translate(model, tok, texts, cfg):
    batch_size = cfg.batch_size
    tok.padding_side = "left"
    model.eval()
    for start in range(0, len(texts), batch_size):
        prompts = [prompt(tok, text, cfg) for text in texts[start : start + batch_size]]
        x = tok(
            prompts, return_tensors="pt", padding=True, add_special_tokens=False
        ).to(model.device)
        x.pop("token_type_ids", None)
        y = model.generate(
            **x,
            max_new_tokens=cfg.max_new_tokens,
            do_sample=False,
            num_beams=1,
            pad_token_id=tok.pad_token_id,
            eos_token_id=tok.eos_token_id,
        )
        yield from tok.batch_decode(
            y[:, x.input_ids.shape[1] :], skip_special_tokens=True
        )


def evaluate(df, cfg):
    from sacrebleu.metrics import BLEU

    tok = AutoTokenizer.from_pretrained(cfg.name, revision=cfg.revision)
    model = AutoModelForCausalLM.from_pretrained(
        cfg.name, revision=cfg.revision, dtype=torch.float16, device_map={"": 0}
    )
    result = df[["id", "source", "en", "ru"]].copy()
    result["prediction"] = list(translate(model, tok, result.en.tolist(), cfg))
    return result, metrics(result, BLEU(), cfg)


def metrics(result, metric, cfg):
    rows = []
    for name, d in [("all", result), *result.groupby("source")]:
        value = metric.corpus_score(d.prediction.tolist(), [d.ru.tolist()])
        rows.append(
            {
                "source": name,
                "n": len(d),
                "bleu": value.score,
                "signature": str(metric.get_signature()),
                "model": cfg.name,
                "revision": cfg.revision,
            }
        )
    return pd.DataFrame(rows)
