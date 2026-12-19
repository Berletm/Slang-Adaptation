"""Cache only the Marian tokenizer and LaBSE inference files."""

import json
from pathlib import Path

from huggingface_hub import snapshot_download

from slang_adaptation.config import ASSETS, ROOT

paths = {}
for entry, patterns in [
    (ASSETS.marian, ["*.json", "*.spm"]),
    (ASSETS.labse, ["*.json", "*.txt", "*.safetensors"]),
]:
    model = entry.name
    path = snapshot_download(
        model,
        revision=entry.revision,
        allow_patterns=patterns,
        ignore_patterns=["onnx/*", "openvino/*"],
        max_workers=3,
    )
    print(path, flush=True)
    paths[model] = Path(path).name
(ROOT / ".cache").mkdir(exist_ok=True)
(ROOT / ".cache/revisions.json").write_text(json.dumps(paths, indent=2))
