from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MARIAN = "Helsinki-NLP/opus-mt-en-ru"
LABSE = "sentence-transformers/LaBSE"
SOURCES = {
    "dvach_extended": "2ch_dataset.csv",
    "dvach_original": "translated.csv",
    "opensubtitles": "filtered_subtitles.csv",
}


@dataclass(frozen=True)
class Settings:
    seed: int = 42
    max_tokens: int = 256
    min_similarity: float = 0.5
    length_ratio: float = 3
    repeats: int = 3
    subtitle_weight: float = 2
    cpu_batch: int = 8
    gpu_batch: int = 32
