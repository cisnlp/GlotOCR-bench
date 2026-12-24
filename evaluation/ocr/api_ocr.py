"""OCR the benchmark with a model behind an Anthropic-compatible Messages API or an OpenAI-compatible
Chat Completions API (--api openai), for example a LiteLLM proxy.

One request per image, the generic prompt of vlm_ocr.py, temperature 0 (or the API default with --no-temperature).
Messages API: thinking disabled and effort "low". Chat Completions API: reasoning_effort "low"
(gpt-6.1-sol ignores "none" and "minimal", and ignores the Messages API effort).
Without effort "low", Claude models may still think on hard scripts even with thinking disabled.
Writes OUT/<bench file>.parquet with id, markdown and inference_info (the vlm_ocr.py layout), and
OUT/_usage.jsonl with the token counts of every request. Finished files are skipped, so a run can resume.

Usage:
    ANTHROPIC_BASE_URL=... ANTHROPIC_API_KEY=... python api_ocr.py --model claude-fable-5-2 \
        --bench BENCH_DIR --out claude-fable-5-2+img_plain [--files Latn_000.parquet,...] [--limit N]
"""

import argparse
import base64
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import httpx
import pyarrow as pa
import pyarrow.parquet as pq

PROMPT = "Extract all the text in this image, exactly as written. Return only the text."


def media_type(b):
    if b[:8] == b"\x89PNG\r\n\x1a\n":
        return "image/png"
    if b[:3] == b"\xff\xd8\xff":
        return "image/jpeg"
    if b[:4] == b"RIFF" and b[8:12] == b"WEBP":
        return "image/webp"
    raise ValueError("unknown image type")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--api", choices=["anthropic", "openai"], default="anthropic")
    ap.add_argument("--bench", required=True, help="folder with the benchmark parquet files")
    ap.add_argument("--image-column", default="img_plain")
    ap.add_argument("--out", required=True)
    ap.add_argument("--files", help="comma-separated bench file names (default: all)")
    ap.add_argument("--limit", type=int, help="rows per file (tests only; the file is written to OUT/_test/)")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--max-tokens", type=int, default=8192)
    ap.add_argument("--no-temperature", action="store_true",
                    help="send no temperature (models that accept only the default 1, e.g. claude-opus-5-6)")
    args = ap.parse_args()

    base = os.environ["ANTHROPIC_BASE_URL"].rstrip("/")
    key = os.environ["ANTHROPIC_API_KEY"]
    if args.api == "anthropic":
        headers = {"x-api-key": key, "anthropic-version": "2023-06-01", "content-type": "application/json"}
        url = f"{base}/v1/messages"
    else:
        headers = {"Authorization": f"Bearer {key}", "content-type": "application/json"}
        url = f"{base}/v1/chat/completions"
    client = httpx.Client(timeout=300)
    out = Path(args.out) / ("_test" if args.limit else "")
    out.mkdir(parents=True, exist_ok=True)
    usage_f = open(out / "_usage.jsonl", "a")
    lock = threading.Lock()
    entry = {"model_id": args.model, "column_name": "markdown",
             **({"provider": "anthropic-messages", "thinking": "disabled", "effort": "low"} if args.api == "anthropic"
                else {"provider": "openai-chat", "reasoning_effort": "low"}),
             "temperature": 1.0 if args.no_temperature else 0.0, "max_tokens": args.max_tokens, "prompt": PROMPT,
             "timestamp": datetime.now().isoformat()}

    def request(img):
        b64 = base64.b64encode(img).decode()
        if args.api == "anthropic":
            return {"model": args.model, "max_tokens": args.max_tokens,
                    "thinking": {"type": "disabled"}, "output_config": {"effort": "low"},
                    "messages": [{"role": "user", "content": [
                        {"type": "image", "source": {"type": "base64", "media_type": media_type(img), "data": b64}},
                        {"type": "text", "text": PROMPT}]}]}
        return {"model": args.model, "max_completion_tokens": args.max_tokens, "reasoning_effort": "low",
                "messages": [{"role": "user", "content": [
                    {"type": "image_url", "image_url": {"url": f"data:{media_type(img)};base64,{b64}"}},
                    {"type": "text", "text": PROMPT}]}]}

    def parse(d):
        """(text, usage in the Messages API shape, stop reason, block kinds)"""
        if args.api == "anthropic":
            text = "".join(c.get("text", "") for c in d.get("content", []) if c.get("type") == "text")
            return text, d.get("usage"), d.get("stop_reason"), sorted({c.get("type") for c in d.get("content", [])})
        c, u = d["choices"][0], d.get("usage") or {}
        reasoning = (u.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0
        usage = {"input_tokens": u.get("prompt_tokens"), "output_tokens": u.get("completion_tokens"),
                 "output_tokens_details": {"thinking_tokens": reasoning}}
        return c["message"].get("content") or "", usage, c.get("finish_reason"), ["text"]

    def ocr(rid, img, fname=""):
        body = request(img)
        if not args.no_temperature:
            body["temperature"] = 0.0
        for attempt in range(8):
            try:
                r = client.post(url, headers=headers, json=body)
            except httpx.HTTPError as e:
                err = repr(e)
            else:
                if r.status_code == 200:
                    text, usage, stop, kinds = parse(r.json())
                    with lock:
                        usage_f.write(json.dumps({"file": fname, "id": rid, "usage": usage, "stop": stop,
                                                  "blocks": kinds}) + "\n")
                        usage_f.flush()
                    return text.strip()
                err = f"{r.status_code} {r.text[:300]}"
                if r.status_code in (400, 401, 403, 404) and "overloaded" not in r.text.lower():
                    raise RuntimeError(err)
            time.sleep(min(60, 2 ** attempt))
        raise RuntimeError(f"{rid}: {err}")

    files = sorted(Path(args.bench).glob("*.parquet"))
    if args.files:
        keep = set(args.files.split(","))
        files = [f for f in files if f.name in keep]
    t0 = time.time()
    with ThreadPoolExecutor(args.workers) as pool:
        for f in files:
            if (out / f.name).exists():
                continue
            t = pq.read_table(f, columns=["id", args.image_column])
            if args.limit:
                t = t.slice(0, args.limit)
            ids = t.column("id").to_pylist()
            imgs = [x["bytes"] for x in t.column(args.image_column).to_pylist()]
            texts = list(pool.map(ocr, ids, imgs, [f.name] * len(ids)))
            o = pa.table({"id": ids, "markdown": texts, "inference_info": [json.dumps([entry])] * len(ids)})
            pq.write_table(o, out / f.name)
            print(f"{f.name}: {len(ids)} rows, {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
