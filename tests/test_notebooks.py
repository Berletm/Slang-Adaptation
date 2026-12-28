import ast
import json
from pathlib import Path

import nbformat
import pandas as pd
import pytest
import torch

from slang_adaptation.config import ROOT


def notebook(number):
    (path,) = (ROOT / "notebooks").glob(f"{number:02}_*.ipynb")
    nb = nbformat.read(path, as_version=4)
    nbformat.validate(nb)
    return [cell for cell in nb.cells if cell.cell_type == "code"]


def statements(number):
    for cell in notebook(number):
        code = cell.source.removeprefix("%%capture setup\n")
        yield from ast.parse(code).body


def execute(node, ns):
    exec(compile(ast.Module([node], type_ignores=[]), "notebook", "exec"), ns)  # noqa: S102


@pytest.mark.parametrize("number", [1, 2, 3, 6, 7, 8, 9])
def test_notebook_settings(number):
    ns = {"Path": Path}
    for node in statements(number):
        if (
            isinstance(node, ast.Assign)
            and getattr(node.targets[0], "id", None)
            in {
                "OVERRIDES",
                "PARAMS",
                "NUM_BEAMS",
                "MAX_NEW_TOKENS",
                "SPLIT",
                "SEED",
                "METRICS",
            }
            and isinstance(node.value, (ast.List, ast.Dict, ast.Constant))
        ):
            execute(node, ns)
    if number in (1, 2):
        assert ns["OVERRIDES"] == []
    elif number == 3:
        assert ns["OVERRIDES"] == ["model.mode=smoke"]
    elif number == 6:
        assert ns["PARAMS"]["quant"] == "Q5_K_M"
        assert ns["PARAMS"]["gpus"] == [0, 1]
    elif number == 7:
        p = ns["PARAMS"]
        assert (
            p["batch_size"] * p["world_size"] * p["gradient_accumulation_steps"] == 64
        )
        assert p["epochs"] == 5 and p["lora.targets"] == ["q_proj", "v_proj"]
    elif number == 8:
        assert (ns["SPLIT"], ns["METRICS"], ns["NUM_BEAMS"]) == (
            "test",
            ["bleu", "chrfpp"],
            1,
        )
    else:
        assert (ns["NUM_BEAMS"], ns["MAX_NEW_TOKENS"]) == (4, 2048)


def test_train_preflight(tmp_path, monkeypatch):
    base = tmp_path / "base"
    base.mkdir()
    (base / "config.json").write_text('{"model_type":"hunyuan_v1_dense"}')
    header = json.dumps({"layer.q_proj.weight": {}, "layer.v_proj.weight": {}}).encode()
    (base / "model.safetensors").write_bytes(len(header).to_bytes(8, "little") + header)
    manifest = {"dataset": "E03", "split_version": "expanded-v2", "splits": {}}
    from hashlib import sha256

    for name in ("train", "validation"):
        path = tmp_path / f"{name}.parquet"
        pd.DataFrame(
            [
                {
                    "id": name,
                    "source": "s",
                    "en": "hello",
                    "ru": "привет",
                    "sample_weight": 1.0,
                }
            ]
        ).to_parquet(path)
        manifest["splits"][name] = {
            "rows": 1,
            "max_tokens": 5,
            "sources": {"s": 1},
            "sha256": sha256(path.read_bytes()).hexdigest(),
        }
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    ns = {}
    for node in statements(7):
        if isinstance(node, (ast.Import, ast.ImportFrom, ast.FunctionDef)) or (
            isinstance(node, ast.Assign)
            and isinstance(node.targets[0], ast.Name)
            and node.targets[0].id in {"MODE", "SEED", "OUTPUT", "PARAMS", "EXPERIMENT"}
        ):
            execute(node, ns)
    ns.update(SRC_PATH=ROOT, DATA_PATH=tmp_path, BASE_MODEL_PATH=base)
    ns["check_inputs"]()
    (tmp_path / "manifest.json").write_text("{}")
    with pytest.raises(ValueError, match="expanded-v2"):
        ns["check_inputs"]()


def test_demo_saved_outputs():
    ns = {}
    for node in statements(9):
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", None) in {
            "star_wars",
            "stronger",
            "the_sopranos",
            "gauss",
            "examples",
        }:
            execute(node, ns)
    examples = ns["examples"]
    assert [t for t, _ in examples] == [
        "Star Wars",
        "Stronger",
        "The Sopranos",
        "Теорема Гаусса — Остроградского",
    ]
    outputs = [o.data["text/plain"] for c in notebook(9) for o in c.outputs]
    assert len(outputs) == 8
    for (title, text), out in zip(examples * 2, outputs, strict=True):
        assert out.startswith(title) and text in out and "LoRA E03, эпоха 1" in out


def notebook_setup(cells):
    # Kaggle may strip cell tags. Stop before creating the temporary uv environment.
    imports, settings = cells[:2]
    ns = {}
    assert all(
        isinstance(node, (ast.Import, ast.ImportFrom))
        for node in ast.parse(imports.source).body
    )
    assert settings.source.startswith("SRC_PATH = ")
    for cell in (imports, settings):
        exec(cell.source, ns)  # noqa: S102
    return ns


@pytest.mark.parametrize("number", [3, 8, 9])
def test_notebook_inputs(number, tmp_path, monkeypatch):
    cells = notebook(number)
    monkeypatch.setattr("tempfile.mkdtemp", lambda **kw: tmp_path / "session")
    paths = {"SRC_PATH": ROOT}
    base = tmp_path / "base"
    base.mkdir()
    paths["BASE_MODEL_PATH"] = base
    with (base / "model.safetensors").open("wb") as stream:
        stream.truncate(4077072784)  # Sparse placeholder for the size check.
    for name in (
        "config.json",
        "generation_config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "chat_template.jinja",
    ):
        (base / name).touch()
    if number != 9:
        paths["DATA_PATH"] = tmp_path / "data"
        paths["DATA_PATH"].mkdir()
        for name in (
            "manifest.json",
            "train.parquet",
            "validation.parquet",
            "test.parquet",
        ):
            (paths["DATA_PATH"] / name).touch()
    if number != 3:
        paths["CHECKPOINT_PATH"] = tmp_path / "adapter"
        paths["CHECKPOINT_PATH"].mkdir()
        for name in ("adapter_config.json", "adapter_model.safetensors"):
            (paths["CHECKPOINT_PATH"] / name).touch()

    def check():
        ns = notebook_setup(cells)
        ns.update(paths)
        for cell in cells[2:]:
            assert not cell.source.startswith("VENV =")
            exec(cell.source, ns)  # noqa: S102
            if "SESSION" in ns:
                break
        assert ns["SESSION"] == tmp_path / "session"

    check()
    if number != 3:
        weights = paths["CHECKPOINT_PATH"] / "adapter_model.safetensors"
        weights.unlink()
        with pytest.raises(FileNotFoundError, match="CHECKPOINT_PATH"):
            check()
        weights.touch()
    (base / "model.safetensors").unlink()
    with pytest.raises(FileNotFoundError, match="BASE_MODEL_PATH"):
        check()


def test_demo_render_and_export(tmp_path):
    from zipfile import ZipFile

    cells = notebook(9)
    ns = notebook_setup(cells)
    for node in statements(9):
        if isinstance(node, ast.FunctionDef) and node.name in {
            "conversation",
            "panel",
            "pair",
            "card",
            "compare",
        }:
            execute(node, ns)

    def fake_inference(*args):
        data = pd.read_csv(args[args.index("--input") + 1])
        work = Path(args[args.index("--output") + 1])
        work.mkdir()
        pd.concat(
            [data.assign(num_beams=n, baseline="База", lora="LoRA") for n in (1, 4)]
        ).to_csv(work / "translations.csv", index=False)
        (work / "settings.json").write_text('{"adapter_name":"test"}')

    shown = []
    ns.update(
        run_python=fake_inference,
        SESSION=tmp_path,
        OUTPUT=tmp_path,
        display=shown.append,
    )
    ns["demo"] = ns["compare"](pd.DataFrame({"title": ["Example"], "en": ["A < B"]}))
    ns["custom"] = None
    assert "A &lt; B" in shown[0].data
    assert all(
        label in shown[0].data for label in ("LoRA test", "Greedy", "Beam × 4", "База")
    )
    exec(cells[-1].source, ns)  # noqa: S102
    with ZipFile(ns["archive"]) as z:
        assert set(z.namelist()) == {"translations.csv", "settings.json"}
        assert pd.read_csv(z.open("translations.csv")).num_beams.tolist() == [1, 4]
