"""Entrypoint for torchrun on a single Kaggle host."""

import json
import os
import sys
from datetime import timedelta
from pathlib import Path

import pandas as pd
import torch
import torch.distributed as dist
from transformers import AutoModelForCausalLM, AutoTokenizer

from . import hymt
from .config import ROOT, compose_config
from .training import fit, smoke


def main():
    run = Path(sys.argv[1])
    cfg = compose_config(*sys.argv[2:]).model
    local = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local)
    dist.init_process_group("nccl", timeout=timedelta(minutes=30))
    try:
        rank = dist.get_rank()
        world = dist.get_world_size()
        if cfg.world_size != world or cfg.mode not in ["train", "smoke"]:
            raise ValueError("Check mode and world size")
        torch.manual_seed(cfg.seed)
        torch.cuda.reset_peak_memory_stats(local)
        tok = AutoTokenizer.from_pretrained(cfg.name, revision=cfg.revision)
        base = AutoModelForCausalLM.from_pretrained(
            cfg.name, revision=cfg.revision, dtype=torch.float16, device_map={"": local}
        )
        model = hymt.attach(base, cfg)
        if not rank:
            model.print_trainable_parameters()
        train = pd.read_parquet(ROOT / "data/processed/train.parquet")
        if cfg.mode == "smoke":
            stats = smoke(model, tok, train, cfg, rank, world)
            results = [None] * world
            dist.all_gather_object(results, stats)
            if not rank:
                run.mkdir(parents=True, exist_ok=False)
                (run / "memory.json").write_text(json.dumps(results, indent=2))
                print(results, flush=True)
        else:
            val = pd.read_parquet(ROOT / "data/processed/validation.parquet")
            fit(model, tok, train, val, cfg, run)
        dist.barrier()
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
