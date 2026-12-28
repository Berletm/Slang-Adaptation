from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy

import pandas as pd
import torch
import torch.distributed as dist
from huggingface_hub import snapshot_download
from tqdm import tqdm
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoTokenizer,
    GenerationConfig,
)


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
    model.peft_config["default"].base_model_name_or_path = cfg.name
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


@torch.inference_mode()
def translate(
    model, tok, texts, cfg, *, desc="Baseline", show_progress=True, require_eos=False
):
    batch_size = cfg.batch_size
    # Reset only sampling controls inherited from Tencent. Keep its repetition penalty.
    generation = deepcopy(model.generation_config)
    defaults = GenerationConfig()
    for field in ("temperature", "top_p", "top_k"):
        setattr(generation, field, getattr(defaults, field))
    generation.do_sample = False
    tok.padding_side = "left"
    model.eval()
    for start in tqdm(
        range(0, len(texts), batch_size),
        desc=desc,
        unit="batch",
        disable=not show_progress,
        mininterval=1,
    ):
        prompts = [prompt(tok, text, cfg) for text in texts[start : start + batch_size]]
        x = tok(
            prompts, return_tensors="pt", padding=True, add_special_tokens=False
        ).to(model.device)
        x.pop("token_type_ids", None)
        y = model.generate(
            **x,
            max_new_tokens=cfg.max_new_tokens,
            generation_config=generation,
            num_beams=cfg.get("num_beams", 1),
            pad_token_id=tok.pad_token_id,
            eos_token_id=tok.eos_token_id,
        )
        if (
            require_eos
            and not (y[:, x.input_ids.shape[1] :] == tok.eos_token_id).any(dim=1).all()
        ):
            raise RuntimeError(
                f"Генерация не завершена в батче {start + 1}. Увеличьте MAX_NEW_TOKENS."
            )
        yield from tok.batch_decode(
            y[:, x.input_ids.shape[1] :], skip_special_tokens=True
        )


def merge_predictions(shards, size):
    """Restore positional order, including repeated texts and non-range indices."""
    ordered = [None] * size
    for shard in shards:
        for index, prediction in shard:
            if not 0 <= index < size or ordered[index] is not None:
                raise ValueError(f"Invalid or duplicate prediction index {index}")
            if not isinstance(prediction, str):
                raise TypeError(f"Invalid prediction at {index}")
            ordered[index] = prediction
    if None in ordered:
        raise ValueError(f"Missing prediction at {ordered.index(None)}")
    return ordered


def _inference_copy(model, device):
    # Copy tensors directly to the spare GPU, without doubling memory on the
    # training GPU. Memoization preserves tied weights and bound PEFT methods.
    memo = {id(t): t.detach().to(device) for t in model.buffers()}
    for p in model.parameters():
        memo[id(p)] = torch.nn.Parameter(p.detach().to(device), requires_grad=False)
    return deepcopy(model, memo)


def parallel_predictions(model, tok, df, cfg, *, desc, rank=0, world=1):
    """One strided shard per visible device on a single host, even outside DDP."""
    count = (
        max(world, torch.cuda.device_count()) if model.device.type == "cuda" else world
    )
    devices = range(rank, count, world)
    model.eval()
    # Finish copying before generate mutates tokenizer or PEFT state.
    replicas = {rank: (model, tok)}
    for device in devices[1:]:
        if device < len(df):
            replicas[device] = (
                _inference_copy(model, torch.device("cuda", device)),
                deepcopy(tok),
            )

    def generate(device):
        positions = range(device, len(df), count)
        if not positions:
            return []
        replica, tokenizer = replicas[device]
        texts = df.en.iloc[device::count].tolist()
        decoded = translate(
            replica, tokenizer, texts, cfg, desc=desc, show_progress=device == 0
        )
        return list(zip(positions, decoded, strict=True))

    if len(devices) == 1:
        local = generate(rank)
    else:

        def on_device(device):
            with torch.cuda.device(device):
                return generate(device)

        with ThreadPoolExecutor(max_workers=len(devices)) as pool:
            local = [pair for shard in pool.map(on_device, devices) for pair in shard]
    if world == 1:
        return merge_predictions([local], len(df))
    shards = [None] * world
    dist.all_gather_object(shards, local)
    return merge_predictions(shards, len(df))


def translation_rows(df, predictions, cfg, epoch, run_id):
    """Epoch zero denotes the unadapted base model."""
    return df[["id", "source", "en", "ru"]].assign(
        prediction=list(predictions),
        model=cfg.name,
        revision=cfg.revision,
        run_id=run_id,
        epoch=epoch,
        checkpoint=f"epoch_{epoch:02d}" if epoch else "baseline",
    )


def load_base(path, device, precision="fp16"):
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        path,
        local_files_only=True,
        dtype={"fp16": torch.float16, "fp32": torch.float32}[precision],
        device_map={"": device},
    )
    return tok, model


def evaluate(df, cfg, base_path):
    from sacrebleu.metrics import BLEU

    tok, model = load_base(base_path, 0)
    result = translation_rows(
        df,
        parallel_predictions(model, tok, df, cfg, desc="Baseline"),
        cfg,
        0,
        "baseline",
    )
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
