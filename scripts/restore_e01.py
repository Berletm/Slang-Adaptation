import argparse
import json
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]


def main():
    manifest = json.loads((ROOT / "configs/manifests/original.json").read_text(encoding="utf-8"))
    parser = argparse.ArgumentParser(
        description="Verify the private E01 archive and restore only the two pinned Parquet files."
    )
    parser.add_argument(
        "archive", type=Path, nargs="?", default=ROOT / "dist" / manifest["archive"]
    )
    parser.add_argument("--check", action="store_true", help="Verify without writing")
    args = parser.parse_args()
    if sha256(args.archive.read_bytes()).hexdigest() != manifest["sha256"]:
        parser.error("Archive SHA-256 differs from E01")

    output = ROOT / "data/e01"
    files = {}
    with ZipFile(args.archive) as archive:
        for name in ("train.parquet", "validation.parquet"):
            info = manifest["files"][name]
            content = archive.read(name)
            if len(content) != info["bytes"] or sha256(content).hexdigest() != info["sha256"]:
                parser.error(f"Invalid E01 file: {name}")
            path = output / name
            if path.exists() and path.read_bytes() != content:
                parser.error(f"Refusing to overwrite {path}")
            files[path] = content
            print(f"{name}: {info['rows']} rows, {len(content)} bytes, SHA-256 OK")

    if not args.check:
        output.mkdir(parents=True, exist_ok=True)
        for path, content in files.items():
            if not path.exists():
                with path.open("xb") as stream:
                    stream.write(content)


if __name__ == "__main__":
    main()
