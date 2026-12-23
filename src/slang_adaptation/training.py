"""Distributed LoRA training with token-weighted losses and TensorBoard."""

import csv
from contextlib import nullcontext
from itertools import batched
from math import ceil
from pathlib import Path

import torch
import torch.distributed as dist
from omegaconf import OmegaConf
from torch.nn.parallel import DistributedDataParallel
from tqdm import tqdm

from . import hymt


def snapshot(model):
    return torch.cat(
        [
            p.detach().flatten().to(device="cpu", dtype=torch.float32)
            for p in model.parameters()
            if p.requires_grad
        ]
    )


def relative_change(previous, current):
    return ((current - previous).norm() / previous.norm().clamp_min(1e-12)).item()


def batches(tokenizer, pairs, indexes, cfg, device):
    for start in range(0, len(indexes), cfg.batch_size):
        group = [pairs[i] for i in indexes[start : start + cfg.batch_size]]
        length = max(len(p[0]) for p in group)
        if length > cfg.max_length:
            raise ValueError(f"Sequence of {length} tokens exceeds model.max_length")
        yield hymt.batch(tokenizer, group, length, device)


def update(model, window, opt, scaler, cfg):
    """One optimizer step over the actual target tokens on all ranks."""
    opt.zero_grad(set_to_none=True)
    counts = torch.stack([(x["labels"] != -100).sum() for x in window])
    tokens = counts.sum().float()
    world = dist.get_world_size() if dist.is_initialized() else 1
    if world > 1:
        dist.all_reduce(tokens)
    total = torch.zeros_like(tokens)
    for i, inputs in enumerate(window):
        sync = world == 1 or i == len(window) - 1
        # Both forward and backward must be inside no_sync.
        with nullcontext() if sync else model.no_sync():
            with torch.autocast(
                "cuda", dtype=torch.float16, enabled=scaler.is_enabled()
            ):
                loss = model(**inputs).loss
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite training loss")
            total += loss.detach().float() * counts[i]
            # DDP averages gradients across ranks on the final backward.
            scaler.scale(loss.float() * (world * counts[i] / tokens)).backward()
    if world > 1:
        dist.all_reduce(total)
    scaler.unscale_(opt)
    # clip_grad_norm_ returns the total norm before modifying the gradients.
    norm = torch.nn.utils.clip_grad_norm_(
        model.parameters(), cfg.clip_grad_norm, error_if_nonfinite=True
    )
    scaler.step(opt)
    scaler.update()
    return (total / tokens).item(), norm.item(), int(tokens.item())


@torch.no_grad()
def validation_loss(model, batches, amp):
    model.eval()
    total = tokens = 0
    for inputs in batches:
        count = (inputs["labels"] != -100).sum().item()
        with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
            total += model(**inputs).loss.item() * count
        tokens += count
    stats = torch.tensor([total, tokens], dtype=torch.float64, device=model.device)
    if dist.is_initialized():
        dist.all_reduce(stats)
    return (stats[0] / stats[1]).item()


def sample_order(weights, seed, rank, world):
    # All ranks reproduce one draw, then take disjoint positions in it.
    size = round(weights.sum().item())
    size += (-size) % world
    return torch.multinomial(
        weights, size, replacement=True, generator=torch.Generator().manual_seed(seed)
    ).tolist()[rank::world]


def wrap(model):
    if not dist.is_initialized():
        return model
    device = model.device
    return DistributedDataParallel(
        model,
        device_ids=[device.index] if device.type == "cuda" else None,
        broadcast_buffers=False,
    )


def predictions(model, tok, val, cfg, rank, world):
    local = list(
        hymt.translate(
            model,
            tok,
            val.en.iloc[rank::world].tolist(),
            cfg,
            desc="Validation · translation",
            show_progress=rank == 0,
        )
    )
    if world == 1:
        return local
    shards = [None] * world
    dist.all_gather_object(shards, local)
    return [shards[i % world][i // world] for i in range(len(val))]


def epoch_schedule(epoch, cfg):
    if any(
        type(n) is not int or n < 1
        for n in (cfg.val_every_n_epochs, cfg.save_every_n_epochs)
    ):
        raise ValueError("Validation and save intervals must be positive integers")
    return epoch % cfg.val_every_n_epochs == 0, epoch % cfg.save_every_n_epochs == 0


def save_adapter(model, tok, path):
    model.save_pretrained(path, save_embedding_layers=False)
    tok.save_pretrained(path)
    print("Saved adapter", path, flush=True)


def save_validation(run, epoch, val, preds, score, best, model, tok, cfg):
    path = run / "validation.csv"
    rows = hymt.translation_rows(val, preds, cfg, epoch, run.name)
    rows.to_csv(path, mode="a", header=not path.exists(), index=False)
    if score > best:
        save_adapter(model, tok, run / "best")
        (run / "best" / "epoch.txt").write_text(str(epoch))
    return max(best, score)


def plot_losses(run, history):
    from matplotlib.figure import Figure
    from matplotlib.ticker import MaxNLocator

    with (run / "loss.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "train_loss", "val_loss"])
        writer.writerows(history)
    fig = Figure(figsize=(8, 4), layout="constrained")
    ax = fig.subplots()
    ax.plot(
        [e for e, _, _ in history],
        [loss for _, loss, _ in history],
        "o-",
        label="Train loss",
    )
    valid = [(e, loss) for e, _, loss in history if loss is not None]
    if valid:
        ax.plot(*zip(*valid), "s--", label="Validation loss", color="tab:orange")
    ax.set(xlabel="Epoch", ylabel="Loss per target token", title="HY-MT · LoRA")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.grid(alpha=0.2)
    ax.legend()
    temp = run / "loss.tmp"
    fig.savefig(temp, format="png", dpi=120)
    temp.replace(run / "loss.png")
    print(f"LOSS_PLOT={run / 'loss.png'}", flush=True)


def make_schedule(opt, cfg, steps):
    from transformers import get_scheduler

    if cfg.scheduler == "constant" and not cfg.warmup_steps:
        return None
    if not 0 <= cfg.warmup_steps < steps:
        raise ValueError(f"warmup_steps must be in [0, {steps})")
    name = "constant_with_warmup" if cfg.scheduler == "constant" else cfg.scheduler
    kwargs = {"num_cycles": cfg.num_cycles} if name == "cosine_with_restarts" else {}
    return get_scheduler(
        name,
        opt,
        num_warmup_steps=cfg.warmup_steps,
        num_training_steps=steps,
        scheduler_specific_kwargs=kwargs,
    )


def fit(model, tok, train, val, cfg, run):
    from sacrebleu.metrics import BLEU
    from torch.utils.tensorboard import SummaryWriter

    run = Path(run)
    rank = dist.get_rank() if dist.is_initialized() else 0
    world = dist.get_world_size() if dist.is_initialized() else 1
    if rank == 0:
        run.mkdir(parents=True, exist_ok=False)
        OmegaConf.save(cfg, run / "model.yaml", resolve=True)
        print(
            f"Effective batch: {world * cfg.batch_size * cfg.gradient_accumulation_steps}",
            flush=True,
        )
    wrapped = wrap(model)
    torch.manual_seed(cfg.seed + rank)
    device = model.device
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = {"adamw": torch.optim.AdamW, "adam": torch.optim.Adam}[cfg.optimizer]
    opt = optimizer(params, lr=cfg.learning_rate)
    scaler = torch.amp.GradScaler(
        "cuda",
        init_scale=128.0,
        enabled=device.type == "cuda" and cfg.precision == "fp16",
    )
    pairs = list(hymt.encode_pairs(tok, train, cfg))
    valid = list(hymt.encode_pairs(tok, val, cfg))
    weights = torch.tensor(train.sample_weight.to_numpy(), dtype=torch.float64)
    effective = world * cfg.batch_size * cfg.gradient_accumulation_steps
    schedule = make_schedule(
        opt, cfg, cfg.epochs * ceil(round(weights.sum().item()) / effective)
    )
    val_cfg = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))
    val_cfg.batch_size = cfg.val_batch_size
    previous = snapshot(model)
    step = 0
    best = -1
    history = []
    with (
        SummaryWriter(str(run / cfg.tensorboard_dir)) if rank == 0 else nullcontext()
    ) as writer:
        for epoch in range(1, cfg.epochs + 1):
            validate, save = epoch_schedule(epoch, cfg)
            order = sample_order(weights, cfg.seed + epoch, rank, world)
            wrapped.train()
            total = tokens = 0
            microbatches = batches(tok, pairs, order, cfg, device)
            progress = tqdm(
                batched(microbatches, cfg.gradient_accumulation_steps),
                total=ceil(
                    len(order) / (cfg.batch_size * cfg.gradient_accumulation_steps)
                ),
                desc=f"Train {epoch}/{cfg.epochs}",
                unit="step",
                disable=rank != 0,
                mininterval=1,
            )
            for window in progress:
                loss, norm, count = update(wrapped, window, opt, scaler, cfg)
                if schedule is not None:
                    schedule.step()
                step += 1
                if writer:
                    writer.add_scalar("step/train_loss", loss, step)
                    writer.add_scalar("step/grad_norm_before_clip", norm, step)
                total += loss * count
                tokens += count
                if rank == 0:
                    progress.set_postfix(
                        loss=f"{loss:.4f}", avg=f"{total / tokens:.4f}", refresh=False
                    )
            current = snapshot(model)
            delta = relative_change(previous, current)
            previous = current
            if rank == 0 and save:
                save_adapter(model, tok, run / f"checkpoint-epoch-{epoch:04d}")
            values = {"train_loss": total / tokens, "relative_parameter_change": delta}
            if validate:
                indices = range(rank, len(valid), world)
                valid_loss = validation_loss(
                    model,
                    tqdm(
                        batches(tok, valid, indices, val_cfg, device),
                        total=ceil(len(indices) / val_cfg.batch_size),
                        desc=f"Validation {epoch}/{cfg.epochs} · loss",
                        unit="batch",
                        disable=rank != 0,
                        mininterval=1,
                    ),
                    scaler.is_enabled(),
                )
                preds = predictions(model, tok, val, val_cfg, rank, world)
                if rank == 0:
                    score = BLEU().corpus_score(preds, [val.ru.tolist()]).score
                    values.update(val_loss=valid_loss, val_bleu=score)
                    best = save_validation(
                        run, epoch, val, preds, score, best, model, tok, cfg
                    )
            if rank == 0:
                if epoch == cfg.epochs and not save and not validate:
                    save_adapter(model, tok, run / "last")
                metrics = run / "metrics.csv"
                with metrics.open("a", newline="", encoding="utf-8") as file:
                    writer_csv = csv.DictWriter(
                        file,
                        fieldnames=[
                            "epoch",
                            "train_loss",
                            "relative_parameter_change",
                            "val_loss",
                            "val_bleu",
                        ],
                    )
                    if epoch == 1:
                        writer_csv.writeheader()
                    writer_csv.writerow({"epoch": epoch, **values})
                for tag, value in values.items():
                    writer.add_scalar("epoch/" + tag, value, epoch)
                writer.flush()
                print(epoch, values, flush=True)
                history.append((epoch, values["train_loss"], values.get("val_loss")))
                plot_losses(run, history)
            if world > 1:
                dist.barrier(
                    device_ids=[device.index] if device.type == "cuda" else None
                )
    return best


def smoke(model, tok, df, cfg, rank, world):
    device = model.device
    wrapped = wrap(model)
    size = cfg.batch_size * cfg.gradient_accumulation_steps
    pairs = sorted(hymt.encode_pairs(tok, df, cfg), key=lambda p: -len(p[0]))[
        rank::world
    ][:size]
    if size < 1 or len(pairs) != size:
        raise ValueError("Not enough examples")
    window = [
        hymt.batch(tok, group, cfg.max_length, device)
        for group in batched(pairs, cfg.batch_size)
    ]
    opt = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=cfg.learning_rate
    )
    loss, norm, _ = update(
        wrapped, window, opt, torch.amp.GradScaler("cuda", init_scale=128.0), cfg
    )
    if not norm:
        raise RuntimeError("Zero gradients")
    torch.cuda.synchronize(device)
    return {
        "rank": rank,
        "gpu": torch.cuda.get_device_name(device),
        "global_batch": world * size,
        "batch_per_gpu": cfg.batch_size,
        "gradient_accumulation_steps": cfg.gradient_accumulation_steps,
        "length": cfg.max_length,
        "loss": loss,
        "gradient_norm_before_clip": norm,
        "peak_allocated_GiB": torch.cuda.max_memory_allocated(device) / 2**30,
        "peak_reserved_GiB": torch.cuda.max_memory_reserved(device) / 2**30,
        "total_GiB": torch.cuda.get_device_properties(device).total_memory / 2**30,
    }
