from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def compose_config(*overrides):
    """Compose without changing the working directory or leaving Hydra initialized."""
    from hydra import compose, initialize_config_dir

    with initialize_config_dir(config_dir=str(ROOT / "configs"), version_base="1.3"):
        return compose(config_name="config", overrides=list(overrides))


def asset_registry():
    from hydra import compose, initialize_config_dir

    with initialize_config_dir(config_dir=str(ROOT / "configs"), version_base="1.3"):
        return compose(config_name="assets")


ASSETS = asset_registry()
MARIAN = ASSETS.marian.name
LABSE = ASSETS.labse.name
SOURCES = dict(ASSETS.sources)
