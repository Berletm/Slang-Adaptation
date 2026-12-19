from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MARIAN = "Helsinki-NLP/opus-mt-en-ru"
LABSE = "sentence-transformers/LaBSE"
SOURCES = {
    "dvach_extended": "2ch_dataset.csv",
    "dvach_original": "translated.csv",
    "opensubtitles": "filtered_subtitles.csv",
}


def compose_config(*overrides):
    """Compose without changing the working directory or leaving Hydra initialized."""
    from hydra import compose, initialize_config_module

    with initialize_config_module(
        config_module="slang_adaptation.conf", version_base="1.3"
    ):
        return compose(config_name="config", overrides=list(overrides))
