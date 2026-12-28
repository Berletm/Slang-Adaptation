from contextlib import nullcontext
from threading import Barrier
from types import SimpleNamespace

import pandas as pd
import pytest
import torch

from slang_adaptation import hymt, training


@pytest.mark.parametrize("size,devices", [(7, 3), (2, 4), (5, 1), (1140, 2)])
def test_parallel_order(monkeypatch, size, devices):
    df = pd.DataFrame({"en": [str(i // 2) for i in range(size)]}, index=[7] * size)
    sync = Barrier(min(size, devices), timeout=10)
    calls = {}

    def fake_model(device):
        return SimpleNamespace(device=device, eval=lambda: None)

    def decode(model, tok, texts, cfg, **kwargs):
        idx = model.device.index
        calls[idx] = texts
        sync.wait()
        return [f"{idx}:{text}" for text in texts]

    monkeypatch.setattr(torch.cuda, "device_count", lambda: devices)
    monkeypatch.setattr(torch.cuda, "device", lambda i: nullcontext())
    monkeypatch.setattr(
        hymt, "_inference_copy", lambda model, device: fake_model(device)
    )
    monkeypatch.setattr(hymt, "translate", decode)
    result = hymt.parallel_predictions(
        fake_model(torch.device("cuda", 0)), None, df, None, desc="Baseline"
    )
    assert result == [f"{i % devices}:{i // 2}" for i in range(size)]
    assert sum(map(len, calls.values())) == size


@pytest.mark.parametrize(
    "shards", [[[(0, "a")], [(0, "b")]], [[(1, "a")]], [[(-1, "x"), (0, "y")]]]
)
def test_bad_positions(shards):
    with pytest.raises(ValueError):
        hymt.merge_predictions(shards, 2)


def _ddp(rank, rendezvous):
    from unittest.mock import patch

    import torch.distributed as dist

    dist.init_process_group("gloo", rank=rank, world_size=2, init_method=rendezvous)
    try:
        model = SimpleNamespace(device=torch.device("cpu"), eval=lambda: None)
        with patch.object(
            hymt, "translate", side_effect=lambda m, t, texts, c, **kw: texts
        ):
            for size in (7, 1):
                df = pd.DataFrame({"en": [str(i) for i in range(size)]})
                result = training.predictions(model, None, df, None, rank, 2)
                assert result == df.en.tolist()
    finally:
        dist.destroy_process_group()


def test_ddp_uneven_and_empty_shard(tmp_path):
    torch.multiprocessing.spawn(_ddp, args=((tmp_path / "store").as_uri(),), nprocs=2)
