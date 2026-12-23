"""Run inside the temporary GPU environment, including baseline inference."""

import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd
import torch
from omegaconf import OmegaConf

from . import hymt
from .config import compose_config


def main():
    action, work, data, base_path, *overrides = sys.argv[1:]
    work = Path(work)
    cfg = compose_config(*overrides).model
    if cfg.mode not in {"smoke", "baseline", "train"}:
        raise ValueError(f"Unknown model.mode {cfg.mode}")
    data = Path(data)
    if action == "check":
        print(OmegaConf.to_yaml(cfg, resolve=True), flush=True)
        import pyarrow.parquet as pq

        from . import worker

        print(
            "Python",
            sys.executable,
            "torch",
            torch.__version__,
            "CUDA",
            torch.version.cuda,
            flush=True,
        )
        for name in ("train", "validation"):
            table = pq.ParquetFile(data / f"{name}.parquet")
            print(name, table.metadata.num_rows)
        print("DDP", worker.__file__)
        for i in range(torch.cuda.device_count()):
            print(i, torch.cuda.get_device_name(i), torch.cuda.mem_get_info(i))
        return
    if action != "run":
        raise ValueError(action)
    print(OmegaConf.to_yaml(cfg, resolve=True), flush=True)
    required = 1 if cfg.mode == "baseline" else cfg.world_size
    if torch.cuda.device_count() < required:
        raise RuntimeError(f"Need {required} CUDA devices for {cfg.mode}")
    work.mkdir(parents=True, exist_ok=True)
    if cfg.mode == "baseline":
        translations, scores = hymt.evaluate(
            pd.read_parquet(data / "validation.parquet"), cfg, base_path
        )
        translations.to_csv(work / "hymt_baseline.csv", index=False)
        scores.to_csv(work / "hymt_bleu.csv", index=False)
        print(scores.to_string(index=False))
        return
    run = work / "runs" / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    print("Каталог запуска", run, flush=True)
    subprocess.run(
        [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--standalone",
            f"--nproc-per-node={cfg.world_size}",
            "--module",
            "slang_adaptation.worker",
            str(run),
            str(data),
            base_path,
            *overrides,
        ],
        check=True,
        env=os.environ.copy(),
    )
    if cfg.mode == "smoke":
        print(pd.read_json(run / "memory.json").to_string(index=False))
    else:
        print("TensorBoard", run / cfg.tensorboard_dir)
        if (run / "best").exists():
            print("Лучший адаптер", run / "best")


if __name__ == "__main__":
    main()
