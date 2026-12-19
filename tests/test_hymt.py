import pandas as pd
import pytest
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

from slang_adaptation import hymt as hy


def test_tiny_hymt():
    pytest.importorskip("peft")
    from sacrebleu.metrics import BLEU

    from slang_adaptation.config import compose_config

    cfg = compose_config("model.max_new_tokens=2").model
    path = hy.assets(cfg)
    tok = AutoTokenizer.from_pretrained(path)
    df = pd.DataFrame(
        {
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
