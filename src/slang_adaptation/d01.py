"""RU to EN. One pinned llama-server per GPU, sharing one queue of original comments."""

import argparse
import csv
import hashlib
import json
import os
import random
import re
import shutil
import socket
import subprocess
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import ExitStack, contextmanager
from pathlib import Path
from queue import Queue
from zipfile import ZIP_DEFLATED, ZipFile

from omegaconf import OmegaConf
from tqdm import tqdm

from .config import compose_config
from .translation_inputs import read_input


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def gpu_memory():
    data = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=index,memory.used,memory.free",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    )
    return {
        i: (used, free)
        for i, used, free in (map(int, line.split(",")) for line in data.splitlines())
    }


def check(c):
    if c.quant not in c.sha256:
        raise ValueError("quant must be Q5_K_M or Q4_K_M")
    for k in ("slots", "context", "max_tokens", "smoke_rows", "save_every"):
        if type(c[k]) is not int or c[k] < 1:
            raise ValueError(k)
    if c.context - c.max_tokens < 256 or c.context > 32768:
        raise ValueError("context must allow max_tokens + 256 and be <=32768")
    if not (
        0 <= c.temperature <= 2
        and 0 < c.top_p <= 1
        and type(c.seed) is int
        and 0 <= c.seed < 2**31
    ):
        raise ValueError("temperature, top_p or seed")
    mem = gpu_memory()
    if (
        not c.gpus
        or len(set(c.gpus)) != len(c.gpus)
        or any(type(i) is not int or i not in mem for i in c.gpus)
    ):
        raise ValueError(f"gpus={c.gpus}, available={mem}")
    if c.smoke_rows < len(c.gpus) * c.slots:
        raise ValueError("smoke_rows must cover all parallel slots")
    print("GPU MiB (used, free)", mem, flush=True)


def check_space(c, cache):
    from huggingface_hub import try_to_load_from_cache

    cache.mkdir(parents=True, exist_ok=True)
    name = f"huihui-ai_Qwen3-14B-abliterated-{c.quant}.gguf"
    cached = try_to_load_from_cache(
        c.repo, name, revision=c.revision, cache_dir=str(cache)
    )
    size = {"Q5_K_M": 10514566208, "Q4_K_M": 9001749568}[c.quant]
    need = 2 * 2**30
    if not isinstance(cached, str) or Path(cached).stat().st_size != size:
        need += size
    free = shutil.disk_usage(cache).free
    if free < need:
        raise OSError(
            f"BASE_MODEL_PATH {cache}: {free / 2**30:.1f} GiB free, need {need / 2**30:.1f} GiB including build reserve"
        )


def prepare(c, cache):
    from huggingface_hub import hf_hub_download

    cache.mkdir(parents=True, exist_ok=True)
    name = f"huihui-ai_Qwen3-14B-abliterated-{c.quant}.gguf"
    path = Path(
        hf_hub_download(c.repo, name, revision=c.revision, cache_dir=str(cache))
    )
    if digest(path) != c.sha256[c.quant]:
        raise ValueError(f"SHA-256 mismatch: {path}")
    return path


def build(c, session):
    root = session / "llama.cpp"
    binary = root / "build/bin/llama-server"
    if not binary.exists():
        if not (root / "CMakeLists.txt").exists():
            root.mkdir(exist_ok=True)
            tar = session / "llama.tar.gz"
            subprocess.run(
                [
                    "curl",
                    "-fsSL",
                    "--retry",
                    "3",
                    f"https://codeload.github.com/ggml-org/llama.cpp/tar.gz/{c.llama_commit}",
                    "-o",
                    str(tar),
                ],
                check=True,
            )
            subprocess.run(
                ["tar", "-xzf", str(tar), "-C", str(root), "--strip-components=1"],
                check=True,
            )
        for args in [
            [
                "-S",
                ".",
                "-B",
                "build",
                "-DGGML_CUDA=ON",
                "-DCMAKE_CUDA_ARCHITECTURES=75",
                "-DLLAMA_CURL=OFF",
                "-DCMAKE_BUILD_TYPE=Release",
            ],
            ["--build", "build", "--target", "llama-server", "-j", "2"],
        ]:
            subprocess.run(["cmake", *args], cwd=root, check=True)
    return binary


def request(url, body=None):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(
        url, data=data, headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=600 if body else 3) as r:
        return json.load(r)


@contextmanager
def server(binary, model, gpu, c, slots, session):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    log = session / f"gpu_{gpu}.log"
    cmd = [
        str(binary),
        "-m",
        str(model),
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "-ngl",
        "99",
        "-np",
        str(slots),
        "-c",
        str(c.context * slots),
        "-b",
        "512",
        "-ub",
        "128",
        "-cb",
        "--no-context-shift",
        "-t",
        "2",
    ]
    with log.open("w") as out:
        proc = subprocess.Popen(
            cmd,
            env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu)),
            stdout=out,
            stderr=subprocess.STDOUT,
        )
        try:
            for _ in range(300):
                if proc.poll() is not None:
                    raise RuntimeError(f"GPU {gpu} startup: {log.read_text()[-1500:]}")
                try:
                    if request(url + "/health").get("status") == "ok":
                        break
                except OSError:
                    pass
                time.sleep(1)
            else:
                raise TimeoutError(f"GPU {gpu}: {log}")
            if gpu_memory()[gpu][0] < 7500:
                raise RuntimeError(f"GPU {gpu}: weights not resident, inspect {log}")
            yield url
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


def split(text):
    cuts = [
        m.end()
        for m in re.finditer(r"\s+", text)
        if len(text) * 0.25 < m.end() < len(text) * 0.75
    ]
    i = min(cuts, key=lambda x: abs(x - len(text) / 2)) if cuts else len(text) // 2
    return text[:i].strip(), text[i:].strip()


def translate(row, url, gpu, c):
    start = time.monotonic()
    counts = [0, 0, 0]

    def part(text):
        # Qwen3 ChatML with the empty reasoning block already completed.
        clean = text.replace("<|", "< |")
        prompt = (
            f"<|im_start|>system\n{c.instruction}<|im_end|>\n"
            f"<|im_start|>user\n{clean}<|im_end|>\n"
            "<|im_start|>assistant\n<think>\n\n</think>\n\n"
        )
        tokens = request(
            url + "/tokenize",
            {"content": prompt, "parse_special": True, "add_special": False},
        )["tokens"]
        if len(tokens) + c.max_tokens + 4 <= c.context:
            body = {
                "prompt": tokens,
                "n_predict": c.max_tokens,
                "temperature": c.temperature,
                "seed": c.seed,
                "stop": ["<|im_end|>", "<|im_start|>"],
                "cache_prompt": False,
            }
            if c.temperature:
                body["top_p"] = c.top_p
            result = request(url + "/completion", body)
            counts[0] += len(tokens)
            counts[1] += result["tokens_predicted"]
            if (
                result.get("stop_type") != "limit"
                and not result.get("truncated")
                and result["tokens_predicted"] < c.max_tokens
            ):
                out = result["content"].strip()
                if not out or re.search(r"</?think>", out, re.IGNORECASE):
                    raise ValueError("empty output or reasoning")
                counts[2] += 1
                return out
        if len(text) < 32:
            raise ValueError("context or output limit")
        return " ".join(part(s) for s in split(text))

    out = part(row["ru"].strip())
    return {
        "id": row["id"],
        "en_new": out,
        "review": "possible_refusal"
        if re.search(
            r"^(?:I (?:cannot|can't|am sorry)|I'm sorry|Sorry,)", out, re.IGNORECASE
        )
        else "",
        "gpu": gpu,
        "input_tokens": counts[0],
        "output_tokens": counts[1],
        "parts": counts[2],
        "seconds": round(time.monotonic() - start, 3),
    }


def batch(items, urls, c, slots, record):
    # Round-robin initial wave, then the first free slot takes the next row.
    pool = Queue()
    for _ in range(slots):
        for gpu in urls:
            pool.put(gpu)

    def job(row):
        gpu = pool.get()
        try:
            return translate(row, urls[gpu], gpu, c)
        finally:
            pool.put(gpu)

    start = time.monotonic()
    peak = {g: 0 for g in urls}
    last = -1
    tokens = 0
    with ThreadPoolExecutor(max_workers=pool.qsize()) as executor:
        futures = {executor.submit(job, row): row for row in items}
        for f in tqdm(as_completed(futures), total=len(items), unit="rows"):
            try:
                result = f.result()
            except ValueError as exc:
                result = {"id": futures[f]["id"], "error": str(exc)}
            except Exception:
                for other in futures:
                    other.cancel()
                raise
            record(result)
            tokens += result.get("output_tokens", 0)
            if time.monotonic() - last >= 2:
                mem = gpu_memory()
                for g, previous in peak.items():
                    peak[g] = max(previous, mem[g][0])
                last = time.monotonic()
    elapsed = time.monotonic() - start
    return {
        "rows": len(items),
        "seconds": elapsed,
        "tokens_per_second": tokens / max(elapsed, 0.001),
        "peak_sampled_mib": peak,
    }


def restore(path, signature, ids):
    done = {}
    if path:
        with path.open() as stream:
            for line in stream:
                item = json.loads(line)
                if (
                    item.pop("signature") != signature
                    or item["id"] not in ids
                    or not item["en_new"].strip()
                ):
                    raise ValueError("Resume file does not match data/config")
                done[item["id"]] = item
    return done


def export(run, items, done, errors, stats):
    failed = {r["id"]: r["error"] for r in errors}
    if (
        not done
        or set(done) & set(failed)
        or set(done) | set(failed) != {r["id"] for r in items}
    ):
        raise RuntimeError("Missing or conflicting row IDs, inspect progress.jsonl")
    stats.update(success=len(done), failed=len(failed), complete=not failed)
    if errors:
        (run / "failed.json").write_text(
            json.dumps(errors, ensure_ascii=False, indent=2)
        )
        print(f"PARTIAL: {len(done)}/{len(items)}. Retry with {run / 'progress.jsonl'}")
    with (run / "translations.csv").open("w", encoding="utf8", newline="") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=[
                "id",
                "ru",
                "en_original",
                *(["toxic"] if "toxic" in items[0] else []),
                "en_new",
                "translation_status",
                "review",
                "gpu",
                "input_tokens",
                "output_tokens",
                "parts",
                "seconds",
            ],
        )
        writer.writeheader()
        for row in items:
            result = done.get(row["id"])
            writer.writerow(
                {
                    **row,
                    **(result or {}),
                    "translation_status": "success" if result else "failed",
                }
            )
    stats["flagged_for_review"] = sum(bool(r.get("review")) for r in done.values())
    (run / "metrics.json").write_text(json.dumps(stats, indent=2))
    names = [
        "translations.csv",
        "metrics.json",
        "generation_config.yaml",
        "progress.jsonl",
    ]
    if errors:
        names.append("failed.json")
    tmp = run.with_suffix(".partial")
    with ZipFile(tmp, "w", compression=ZIP_DEFLATED) as z:
        for name in names:
            z.write(run / name, name)
    with ZipFile(tmp) as z:
        if (
            z.testzip()
            or z.namelist() != names
            or any(not f.file_size for f in z.infolist())
        ):
            raise RuntimeError("Bad translation archive")
    tmp.replace(run.with_suffix(".incomplete.zip" if errors else ".zip"))


def main():
    parser = argparse.ArgumentParser()
    for key in ["data", "run", "session", "cache", "params", "resume"]:
        parser.add_argument("--" + key, type=Path, required=key != "resume")
    a = parser.parse_args()
    a.data, experiment, source, items = read_input(a.data)
    c = compose_config("model=d03" if experiment == "D03" else "model=d01").model
    c.merge_with(json.loads(a.params.read_text()))
    check(c)
    print(OmegaConf.to_yaml(c), a.data, a.run, a.cache, flush=True)
    signature = hashlib.sha256(
        (digest(a.data) + OmegaConf.to_yaml(c, sort_keys=True)).encode()
    ).hexdigest()
    done = restore(a.resume, signature, {r["id"] for r in items})
    todo = [r for r in items if r["id"] not in done]
    random.Random(c.seed).shuffle(todo)
    run = a.run
    run.mkdir(parents=True, exist_ok=False)
    OmegaConf.save(
        {
            "model": OmegaConf.to_container(c),
            "input_sha256": digest(a.data),
            "signature": signature,
            "thinking": False,
            "source": source,
            "experiment": experiment,
            "input_file": a.data.name,
        },
        run / "generation_config.yaml",
    )
    errors = []
    stats = {"total": len(items), "resumed": len(done)}
    with (run / "progress.jsonl").open("w") as stream:

        def save(result):
            if "error" in result:
                errors.append(result)
                with (run / "failed.jsonl").open("a") as log:
                    print(json.dumps(result), file=log)
                return
            done[result["id"]] = result
            print(
                json.dumps(dict(signature=signature, **result), ensure_ascii=False),
                file=stream,
                flush=True,
            )
            if len(done) % c.save_every == 0:
                os.fsync(stream.fileno())

        for result in list(done.values()):
            save(result)
        if todo:
            check_space(c, a.cache)
            binary = build(c, a.session)
            model = prepare(c, a.cache)
            for slots in dict.fromkeys([c.slots, min(2, c.slots)]):
                try:
                    with ExitStack() as stack:
                        urls = {
                            i: stack.enter_context(
                                server(binary, model, i, c, slots, a.session)
                            )
                            for i in c.gpus
                        }
                        stats["slots_per_gpu"] = slots
                        smoke = todo[: c.smoke_rows]
                        before = len(done)
                        stats["smoke"] = batch(smoke, urls, c, slots, save)
                        if len(done) == before:
                            raise RuntimeError("Smoke failed: no valid translations")
                        left = todo[len(smoke) :]
                        print(
                            "Smoke",
                            stats,
                            "ETA hours",
                            round(
                                stats["smoke"]["seconds"]
                                * len(left)
                                / len(smoke)
                                / 3600,
                                2,
                            ),
                            flush=True,
                        )
                        if left:
                            stats["main"] = batch(left, urls, c, slots, save)
                        break
                except (RuntimeError, OSError) as exc:
                    logs = " ".join(
                        p.read_text()[-4000:] for p in a.session.glob("gpu_*.log")
                    )
                    if slots <= 2 or not re.search(
                        "out of memory|failed to allocate|cudaMalloc failed",
                        str(exc) + logs,
                        re.IGNORECASE,
                    ):
                        raise
                    print("OOM: retry with 2 slots per GPU", flush=True)
                    todo = [r for r in todo if r["id"] not in done]
                    errors.clear()
    export(run, items, done, errors, stats)
    print(stats)


if __name__ == "__main__":
    main()
