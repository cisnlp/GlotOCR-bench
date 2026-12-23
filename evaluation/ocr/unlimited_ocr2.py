"""Run Unlimited-OCR-2 (baidu/Unlimited-OCR-2) on GlotOCR Bench with SGLang.

Uses uv-scripts/ocr/unlimited-ocr2.py for everything model-specific: the server settings (SERVING:
Baidu's SGLang wheel, environment and launch arguments), the no-repeat n-gram guard
(NGRAM_PROCESSOR) and the text cleaning (clean_page). It sends each benchmark image as a one-page
request with the uv-script's request settings (prompt "<PAGE><image>Multi page parsing.", temperature
0, 8,000 tokens, base mode, page downscaled to 1280 px JPEG). As in the uv-script, a truncated answer
or a lost page boundary gives an empty `markdown`.

Environment (no container): Python 3.12 with sglang==0.5.20 and fastokens==0.3.2, then Baidu's wheel
with --no-deps (the URL in SERVING["wheel"]).

Get the uv-script at the pinned commit:
    hf download uv-scripts/ocr unlimited-ocr2.py --repo-type dataset --revision 7eff9fb9ce571dc0d5d437356372f223f47295f4

Usage:
    python unlimited_ocr2.py --uv-script unlimited-ocr2.py --bench path/to/GlotOCR-bench/v1.0 \
        --image-column img_plain --out unlimited-ocr-2+img_plain [--shard K/N] [--port 8000]
"""

import argparse
import base64
import importlib.util
import io
import json
import os
import signal
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import requests
from PIL import Image

UV_SCRIPTS_COMMIT = "7eff9fb9ce571dc0d5d437356372f223f47295f4"
MAX_SIDE = 1280
MAX_PAGE_TOKENS = 8000


def load_page(image_bytes):
    """The uv-script's load_page for a PNG/JPEG: RGB, longest side 1280, JPEG quality 90."""
    img = Image.open(io.BytesIO(image_bytes))
    img.load()
    img = img.convert("RGB")
    img.thumbnail((MAX_SIDE, MAX_SIDE), Image.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=90)
    return base64.b64encode(buf.getvalue()).decode()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--uv-script", required=True, help="path to uv-scripts/ocr/unlimited-ocr2.py")
    ap.add_argument("--bench", required=True)
    ap.add_argument("--image-column", default="img_plain", choices=["img_plain", "img_old_document"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--shard", default="0/1", help="K/N: run every N-th input file starting at K (one per GPU)")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--concurrency", type=int, default=64, help="requests in flight (the server runs 64)")
    ap.add_argument("--source-dataset-sha", default="6a4b2d6785399357b46af6c989173ba3d9e9be8e")
    args = ap.parse_args()

    spec = importlib.util.spec_from_file_location("uocr2_uv", args.uv_script)
    uv = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(uv)
    S = uv.SERVING

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    k, n = (int(x) for x in args.shard.split("/"))
    files = [f for i, f in enumerate(sorted(Path(args.bench).glob("*.parquet"))) if i % n == k]

    env = {**os.environ, **S["env"], "SGLANG_UOCR_MAX_PAGE_TOKENS": str(MAX_PAGE_TOKENS)}
    cmd = [sys.executable, "-m", "sglang.launch_server", "--model-path", S["model"],
           "--served-model-name", S["served_name"], *S["serve_args"],
           "--host", "127.0.0.1", "--port", str(args.port)]
    server = subprocess.Popen(cmd, env=env, stdout=sys.stderr, stderr=sys.stderr, start_new_session=True)
    base = f"http://127.0.0.1:{args.port}"
    try:
        for _ in range(1800):
            try:
                if requests.get(f"{base}/health", timeout=5).status_code == 200:
                    break
            except requests.RequestException:
                pass
            if server.poll() is not None:
                sys.exit(f"server exited with {server.returncode}")
            time.sleep(2)
        else:
            sys.exit("server did not start")

        def ocr(image_bytes):
            body = {
                "model": S["served_name"],
                "messages": [{"role": "user", "content": [
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{load_page(image_bytes)}"}},
                    {"type": "text", "text": "<PAGE><image>Multi page parsing."}]}],
                "max_tokens": max(8000, MAX_PAGE_TOKENS),
                "temperature": 0,
                "skip_special_tokens": False,
                "images_config": {"crop_mode": False},
                "custom_logit_processor": uv.NGRAM_PROCESSOR,
                "custom_params": {"ngram_size": 35, "window_size": 128, "page_token_id": 128827,
                                  "eos_token_id": 1, "max_page_tokens": MAX_PAGE_TOKENS},
            }
            for attempt in range(3):
                try:
                    r = requests.post(f"{base}/v1/chat/completions", json=body, timeout=3600)
                    r.raise_for_status()
                    choice = r.json()["choices"][0]
                    raw_pages = choice["message"]["content"].split("<PAGE>")[1:]
                    if choice.get("finish_reason") == "length" or len(raw_pages) != 1:
                        return ""  # uv-script: truncated / page_mismatch -> no page_markdown
                    return uv.clean_page(raw_pages[0], False)
                except requests.RequestException:
                    time.sleep(5 * (attempt + 1))
            return ""

        entry = {"model_id": S["model"], "model_name": "Unlimited-OCR-2", "column_name": "markdown",
                 "timestamp": datetime.now().isoformat(), "task": "ocr", "temperature": 0,
                 "max_page_tokens": MAX_PAGE_TOKENS, "engine": "sglang (Baidu wheel)"}
        t0, total = time.time(), 0
        with ThreadPoolExecutor(args.concurrency) as pool:
            # submit every image of the shard at once so the server always has work; write files in order
            todo = []
            for f in files:
                target = out / f.name
                if target.exists():  # resume
                    total += pq.ParquetFile(target).metadata.num_rows
                    continue
                table = pq.read_table(f)
                todo.append((f, target, [pool.submit(ocr, im["bytes"])
                                         for im in table.column(args.image_column).to_pylist()]))
            for f, target, futs in todo:
                texts = [x.result() for x in futs]
                table = pq.read_table(f)
                table = table.append_column("markdown", pa.array(texts, pa.string()))
                table = table.append_column("inference_info", pa.array([json.dumps([entry])] * len(texts), pa.string()))
                pq.write_table(table, target)
                total += len(texts)
                print(f"{f.name}: {len(texts)} rows, {time.time() - t0:.0f} s", flush=True)
    finally:
        # SGLang workers outlive the parent and keep the port: kill the whole group.
        os.killpg(server.pid, signal.SIGKILL)
        server.wait(timeout=60)

    meta = {"input_dataset": "cis-lmu/GlotOCR-bench", "dataset_config": out.name, "split": "test",
            "image_column": args.image_column, "output_column": "markdown", "task": "ocr",
            "temperature": 0, "max_page_tokens": MAX_PAGE_TOKENS, "max_side": MAX_SIDE,
            "pages_per_request": 1, "total_samples": total, "model": S["model"], "model_parameters": "3.3B",
            "engine_wheel": S["wheel"], "processing_time_minutes": round((time.time() - t0) / 60, 1),
            "source_dataset_sha": args.source_dataset_sha, "pipeline": "uv-scripts/ocr",
            "script": "unlimited-ocr2.py", "uv_scripts_commit": UV_SCRIPTS_COMMIT,
            "wrapper": "github.com/cisnlp/GlotOCR-bench evaluation/ocr/unlimited_ocr2.py", "shard": args.shard,
            "created_at": datetime.now().isoformat()}
    name = "_run_metadata.json" if n == 1 else f"_run_metadata.shard{k}of{n}.json"
    (out / name).write_text(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
