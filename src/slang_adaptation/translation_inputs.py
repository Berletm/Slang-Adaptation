"""Standard-library preflight shared by the Kaggle notebook and translation CLI."""

import csv
from pathlib import Path

SOURCES = {
    "translated.csv": ("D01", "dvach_original", "text", "translation"),
    "2ch_dataset.csv": ("D02", "dvach_extended", "text", "translation"),
    "russian_comments_from_2ch_pikabu.csv": (
        "D03",
        "pikabu_2ch",
        "comment",
        "translated",
    ),
}


def read_input(path: Path):
    if path.is_dir():
        candidates = [path / name for name in SOURCES if (path / name).is_file()]
        if len(candidates) != 1:
            raise ValueError(
                f"DATA_PATH — найдено CSV: {len(candidates)}. Укажите файл напрямую: {', '.join(SOURCES)}"
            )
        path = candidates[0]
    if not path.is_file():
        raise FileNotFoundError(f"DATA_PATH — отсутствует {path}")
    if path.name not in SOURCES:
        raise ValueError(f"DATA_PATH — ожидается один из файлов: {', '.join(SOURCES)}")
    experiment, source, ru, en = SOURCES[path.name]
    items = []
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        missing = {ru, en} - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{path} — отсутствуют колонки {sorted(missing)}")
        for i, row in enumerate(reader, 1):
            if not (row[ru] or "").strip() or row[en] is None:
                raise ValueError(f"{path} — проверьте запись {i}")
            item = {"id": f"{source}:{i}", "ru": row[ru], "en_original": row[en]}
            if "toxic" in row:
                item["toxic"] = row["toxic"]
            items.append(item)
    if not items:
        raise ValueError(f"{path} — нет данных")
    return path, experiment, source, items
