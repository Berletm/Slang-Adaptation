import pandas as pd
import pytest
import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

from slang_adaptation import hymt as hy


def test_tiny_hymt(tmp_path):
    pytest.importorskip("peft")
    from sacrebleu.metrics import BLEU

    from slang_adaptation.config import compose_config

    cfg = compose_config("model.max_new_tokens=2").model
    path = hy.assets(cfg)
    tok = AutoTokenizer.from_pretrained(path)
    df = pd.DataFrame(
        {
            "id": ["x:1", "y:1"],
            "en": ["Hello", "Where did my phone go?"],
            "ru": ["Привет", "Куда делся мой телефон?"],
            "source": ["x", "y"],
        }
    )
    pairs = list(hy.encode_pairs(tok, df, cfg))
    assert pairs[0][1][-1] == tok.eos_token_id
    assert tok.decode([i for i in pairs[0][1][:-1] if i != -100]) == "Привет"
    config = AutoConfig.from_pretrained(path)
    config.hidden_size = 64
    config.num_hidden_layers = 1
    config.intermediate_size = 128
    config.num_attention_heads = 4
    config.num_key_value_heads = 2
    config.head_dim = 16
    config.attention_head_dim = 16
    model = hy.attach(AutoModelForCausalLM.from_config(config), cfg)
    inputs = hy.batch(tok, pairs, 48, "cpu")
    assert (inputs["labels"][inputs["attention_mask"] == 0] == -100).all()
    loss = model(**inputs).loss
    loss.backward()
    assert loss.isfinite() and any(
        p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters()
    )
    assert len(list(hy.translate(model, tok, df.en.tolist(), cfg))) == 2
    assert hy.metrics(df.assign(prediction=df.ru), BLEU(), cfg).iloc[
        0
    ].bleu == pytest.approx(100.0)

    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    from slang_adaptation.training import fit, relative_change

    assert relative_change(torch.tensor([3.0, 4.0]), torch.tensor([6.0, 8.0])) == 1
    cfg.epochs = 2
    cfg.val_every_n_epochs = 2
    cfg.save_every_n_epochs = 1
    cfg.clip_grad_norm = 1e-6
    run = tmp_path / "test_run"
    fit(model, tok, df.assign(sample_weight=1.0), df, cfg, run)
    log = EventAccumulator(str(run / cfg.tensorboard_dir)).Reload()
    for tag in [
        "step/train_loss",
        "step/grad_norm_before_clip",
        "epoch/train_loss",
        "epoch/val_loss",
        "epoch/val_bleu",
        "epoch/relative_parameter_change",
    ]:
        values = log.Scalars(tag)
        assert [v.step for v in values] == (
            [2] if tag.startswith("epoch/val_") else [1, 2]
        )
        assert all(torch.isfinite(torch.tensor(v.value)) for v in values)
    assert log.Scalars("step/grad_norm_before_clip")[0].value > cfg.clip_grad_norm
    assert all(v.value > 0 for v in log.Scalars("epoch/relative_parameter_change"))
    assert (run / "best/adapter_config.json").exists()
    assert (run / "checkpoint-epoch-0001/adapter_config.json").exists()
    assert (run / "checkpoint-epoch-0002/adapter_config.json").exists()
    assert (run / "loss.png").is_file()
    assert pd.read_csv(run / "validation.csv").id.tolist() == df.id.tolist()
    assert pd.read_csv(run / "loss.csv").val_loss.isna().tolist() == [True, False]
