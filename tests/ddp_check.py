# Run with torchrun --standalone --nproc-per-node=2 tests/ddp_check.py.

import tempfile
from pathlib import Path

import pandas as pd
import torch
import torch.distributed as dist
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

from slang_adaptation import hymt
from slang_adaptation.config import compose_config
from slang_adaptation.training import fit, sample_order, snapshot


def check():
    rank = dist.get_rank()
    assert dist.get_world_size() == 2
    torch.manual_seed(42)
    cfg = compose_config(
        "model.batch_size=1",
        "model.epochs=2",
        "model.val_every_n_epochs=1",
        "model.max_new_tokens=2",
    ).model
    path = hymt.assets(cfg)
    tok = AutoTokenizer.from_pretrained(path)
    conf = AutoConfig.from_pretrained(path)
    conf.update(
        {
            "hidden_size": 64,
            "num_hidden_layers": 1,
            "intermediate_size": 128,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 16,
            "attention_head_dim": 16,
        }
    )
    model = hymt.attach(AutoModelForCausalLM.from_config(conf), cfg)
    val = pd.DataFrame(
        {
            "id": [1, 2, 3],
            "source": ["demo"] * 3,
            "en": ["Test", "Hello", "A longer sentence"],
            "ru": ["Тест", "Привет", "Предложение подлиннее"],
        }
    )
    train = val.assign(sample_weight=[2.0, 2.0, 4.0])
    weights = torch.tensor(train.sample_weight.to_numpy())
    assert sample_order(weights, 1, 1, 2) == sample_order(weights, 1, 0, 1)[1::2]
    with tempfile.TemporaryDirectory() as tmp:
        dirs = [tmp]
        dist.broadcast_object_list(dirs, src=0)
        run = Path(dirs[0]) / "run"
        fit(model, tok, train, val, cfg, run)
        params = snapshot(model)
        other = params.clone()
        dist.broadcast(other, src=0)
        torch.testing.assert_close(params, other, rtol=0, atol=0)
        if not rank:
            table = pd.read_csv(run / "validation.csv")
            assert len(table) == 6
            assert table.source.tolist() == ["demo"] * 6
            for epoch in (1, 2):
                assert table.loc[table.epoch == epoch, "id"].tolist() == [1, 2, 3]
            assert len(list((run / cfg.tensorboard_dir).glob("events*"))) == 1
            event = EventAccumulator(str(run / cfg.tensorboard_dir)).Reload()
            for tag in event.Tags()["scalars"]:
                assert [v.step for v in event.Scalars(tag)] == [1, 2]
            print(
                "Verified synchronized adapters, ordered validation and one writer",
                flush=True,
            )
        dist.barrier()


if __name__ == "__main__":
    dist.init_process_group("gloo")
    try:
        check()
    finally:
        dist.destroy_process_group()
