import csv

import pytest

from slang_adaptation.config import compose_config
from slang_adaptation.training import epoch_schedule, plot_losses


def test_independent_schedule():
    cfg = compose_config().model
    assert epoch_schedule(1, cfg) == (False, False)
    assert epoch_schedule(5, cfg) == (True, False)
    assert epoch_schedule(10, cfg) == (True, True)
    cfg.val_every_n_epochs = 3
    assert epoch_schedule(10, cfg) == (False, True)
    cfg.save_every_n_epochs = 0
    with pytest.raises(ValueError):
        epoch_schedule(10, cfg)


def test_sparse_validation_plot(tmp_path):
    history = [(1, 1.3, None)]
    plot_losses(tmp_path, history)
    history.append((2, 1.1, 1.25))
    plot_losses(tmp_path, history)
    assert (tmp_path / "loss.png").read_bytes().startswith(b"\x89PNG")
    with (tmp_path / "loss.csv").open() as f:
        assert [row["val_loss"] for row in csv.DictReader(f)] == ["", "1.25"]
