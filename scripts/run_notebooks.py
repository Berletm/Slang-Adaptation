"""Execute local notebooks and save rendered copies outside version control."""

import os

import nbformat
from nbclient import NotebookClient

from slang_adaptation.config import ROOT

os.environ["HF_HUB_OFFLINE"] = "1"
out = ROOT / "reports/notebooks"
out.mkdir(exist_ok=True, parents=True)
for path in sorted((ROOT / "notebooks").glob("0[12]_*.ipynb")):
    print(path.name, flush=True)
    book = nbformat.read(path, as_version=4)
    client = NotebookClient(
        book,
        timeout=7200,
        kernel_name="python3",
        resources={"metadata": {"path": str(path.parent)}},
    )
    client.execute()
    nbformat.write(book, out / path.name)
    print("OK", flush=True)
