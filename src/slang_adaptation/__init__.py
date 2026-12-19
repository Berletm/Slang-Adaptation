"""Local analysis of English–Russian parallel data."""

import hydra
from omegaconf import DictConfig

from .config import ROOT


@hydra.main(version_base="1.3", config_path=str(ROOT / "configs"), config_name="config")
def main(cfg: DictConfig):
    from .data.pipeline import analyze, prepare

    print(prepare(analyze(cfg.data), cfg.data)[1])
