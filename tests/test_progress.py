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


def test_translations_survive_bleu_decline(tmp_path, monkeypatch):
    import pandas as pd

    from slang_adaptation import training

    (tmp_path / "best").mkdir()
    saved = []
    monkeypatch.setattr(training, "save_adapter", lambda *args: saved.append(args[-1]))
    val = pd.DataFrame(
        {"source": "demo", "en": ["yes", "no"], "id": ["a", "b"], "ru": ["да", "нет"]}
    )
    best = -1
    for epoch, score in [(5, 12.05), (10, 10.56), (15, 9.79)]:
        preds = [f"да {epoch}", f"нет {epoch}"]
        best = training.save_validation(
            tmp_path, epoch, val, preds, score, best, None, None, compose_config().model
        )
    table = pd.read_csv(tmp_path / "validation.csv")
    assert len(table) == 6
    for epoch in [5, 10, 15]:
        rows = table.loc[table.epoch == epoch]
        assert rows.prediction.tolist() == [f"да {epoch}", f"нет {epoch}"]
        assert rows.checkpoint.eq(f"epoch_{epoch:02d}").all()
    assert (tmp_path / "best/epoch.txt").read_text() == "5"
    assert saved == [tmp_path / "best"]
