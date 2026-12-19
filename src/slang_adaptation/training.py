"""Distributed LoRA training with token-weighted losses and TensorBoard."""

from contextlib import nullcontext
from pathlib import Path

import torch
import torch.distributed as dist
from omegaconf import OmegaConf
from torch.nn.parallel import DistributedDataParallel
from torch.utils.tensorboard import SummaryWriter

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


def update(model, inputs, opt, scaler, cfg):
    opt.zero_grad(set_to_none=True)
    with torch.autocast("cuda", dtype=torch.float16, enabled=scaler.is_enabled()):
        loss = model(**inputs).loss
    if not torch.isfinite(loss):
        raise RuntimeError("Non-finite training loss")
    count = (inputs["labels"] != -100).sum()
    stats = torch.stack((loss.detach().float() * count, count.float()))
    world = dist.get_world_size() if dist.is_initialized() else 1
    if world > 1:
        dist.all_reduce(stats)
    # DDP averages gradients across ranks. Weight each rank by its target tokens.
    scaler.scale(loss * (world * count / stats[1])).backward()
    scaler.unscale_(opt)
    # clip_grad_norm_ returns the total norm before modifying the gradients.
    norm = torch.nn.utils.clip_grad_norm_(
        model.parameters(), cfg.clip_grad_norm, error_if_nonfinite=True
    )
    scaler.step(opt)
    scaler.update()
    return (stats[0] / stats[1]).item(), norm.item(), int(stats[1].item())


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
    local = list(hymt.translate(model, tok, val.en.iloc[rank::world].tolist(), cfg))
    if world == 1:
        return local
    shards = [None] * world
    dist.all_gather_object(shards, local)
    return [shards[i % world][i // world] for i in range(len(val))]


def fit(model, tok, train, val, cfg, run):
    from sacrebleu.metrics import BLEU

    run = Path(run)
    rank = dist.get_rank() if dist.is_initialized() else 0
    world = dist.get_world_size() if dist.is_initialized() else 1
    if rank == 0:
        run.mkdir(parents=True, exist_ok=False)
        OmegaConf.save(cfg, run / "model.yaml", resolve=True)
        print(f"Global batch: {world * cfg.batch_size}", flush=True)
    wrapped = wrap(model)
    torch.manual_seed(cfg.seed + rank)
    device = model.device
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=cfg.learning_rate)
    scaler = torch.amp.GradScaler(
        "cuda", init_scale=128.0, enabled=device.type == "cuda"
    )
    pairs = list(hymt.encode_pairs(tok, train, cfg))
    valid = list(hymt.encode_pairs(tok, val, cfg))
    weights = torch.tensor(train.sample_weight.to_numpy(), dtype=torch.float64)
    previous = snapshot(model)
    step = 0
    best = -1
    with (
        SummaryWriter(str(run / cfg.tensorboard_dir)) if rank == 0 else nullcontext()
    ) as writer:
        for epoch in range(1, cfg.epochs + 1):
            order = sample_order(weights, cfg.seed + epoch, rank, world)
            wrapped.train()
            total = tokens = 0
            for inputs in batches(tok, pairs, order, cfg, device):
                loss, norm, count = update(wrapped, inputs, opt, scaler, cfg)
                step += 1
                if writer:
                    writer.add_scalar("step/train_loss", loss, step)
                    writer.add_scalar("step/grad_norm_before_clip", norm, step)
                total += loss * count
                tokens += count
            current = snapshot(model)
            delta = relative_change(previous, current)
            previous = current
            valid_loss = validation_loss(
                model,
                batches(tok, valid, range(rank, len(valid), world), cfg, device),
                scaler.is_enabled(),
            )
            preds = predictions(model, tok, val, cfg, rank, world)
            if rank != 0:
                continue
            score = BLEU().corpus_score(preds, [val.ru.tolist()]).score
            values = {
                "train_loss": total / tokens,
                "val_loss": valid_loss,
                "relative_parameter_change": delta,
                "val_bleu": score,
            }
            for tag, value in values.items():
                writer.add_scalar("epoch/" + tag, value, epoch)
            writer.flush()
            print(epoch, values, flush=True)
            if score > best:
                best = score
                model.save_pretrained(run / "best")
                tok.save_pretrained(run / "best")
                val.assign(prediction=preds).to_csv(run / "validation.csv", index=False)
    return best


def smoke(model, tok, df, cfg, rank, world):
    device = model.device
    wrapped = wrap(model)
    pairs = sorted(hymt.encode_pairs(tok, df, cfg), key=lambda p: -len(p[0]))[
        rank::world
    ][: cfg.batch_size]
    if len(pairs) != cfg.batch_size:
        raise ValueError("Not enough examples")
    inputs = hymt.batch(tok, pairs, cfg.max_length, device)
    opt = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=cfg.learning_rate
    )
    loss, norm, _ = update(
        wrapped, inputs, opt, torch.amp.GradScaler("cuda", init_scale=128.0), cfg
    )
    if not norm:
        raise RuntimeError("Zero gradients")
    torch.cuda.synchronize(device)
    return {
        "rank": rank,
        "gpu": torch.cuda.get_device_name(device),
        "global_batch": world * cfg.batch_size,
        "length": cfg.max_length,
        "loss": loss,
        "gradient_norm_before_clip": norm,
        "peak_allocated_GiB": torch.cuda.max_memory_allocated(device) / 2**30,
        "peak_reserved_GiB": torch.cuda.max_memory_reserved(device) / 2**30,
        "total_GiB": torch.cuda.get_device_properties(device).total_memory / 2**30,
    }
