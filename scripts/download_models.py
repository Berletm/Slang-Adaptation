"""Cache only the Marian tokenizer and LaBSE inference files."""

import json
from pathlib import Path

from huggingface_hub import snapshot_download

REVISIONS = {
    "Helsinki-NLP/opus-mt-en-ru": "bb09c99d180016eac6819df3dae68edb1690fdee",
    "sentence-transformers/LaBSE": "836121a0533e5664b21c7aacc5d22951f2b8b25b",
}
paths = {}
for model, patterns in [
    ("Helsinki-NLP/opus-mt-en-ru", ["*.json", "*.spm"]),
    ("sentence-transformers/LaBSE", ["*.json", "*.txt", "*.safetensors"]),
]:
    path = snapshot_download(
        model,
        revision=REVISIONS[model],
        allow_patterns=patterns,
        ignore_patterns=["onnx/*", "openvino/*"],
        max_workers=3,
    )
    print(path, flush=True)
    paths[model] = Path(path).name
Path(".cache").mkdir(exist_ok=True)
Path(".cache/revisions.json").write_text(json.dumps(paths, indent=2))
