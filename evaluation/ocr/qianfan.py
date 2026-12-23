# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "vllm==0.29.0",
#     "pyarrow",
#     "pillow",
# ]
# ///
"""Run Qianfan-OCR (baidu/Qianfan-OCR) on GlotOCR Bench with vLLM.

Same model call as uv-scripts/ocr/qianfan-ocr.py (prompt mode "ocr", no thinking): prompt
"Parse this document to Markdown.", image as RGB PNG, temperature 0, top_p 1, 8,192 new tokens,
max_model_len 16,384, vLLM 0.29.0 (the version of the uv-script's image). Outputs are written to disk
(the uv-script uploads them to the Hub).

Output: one parquet file per input file, with all input columns plus `markdown` and `inference_info`.

Usage:
    uv run qianfan.py --bench path/to/GlotOCR-bench/v1.0 --image-column img_plain --out qianfan-ocr+img_plain
"""

import argparse
import base64
import io
import json
import time
from datetime import datetime
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image

MODEL = "baidu/Qianfan-OCR"
MODEL_REVISION = "623bf5d"
PROMPT = "Parse this document to Markdown."
MAX_TOKENS = 8_192
TEMPERATURE = 0.0
TOP_P = 1.0


def make_message(image_bytes):
    buf = io.BytesIO()
    Image.open(io.BytesIO(image_bytes)).convert("RGB").save(buf, format="PNG")
    uri = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
    return [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": uri}},
                                         {"type": "text", "text": PROMPT}]}]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bench", required=True, help="folder with the benchmark parquet files")
    ap.add_argument("--image-column", default="img_plain", choices=["img_plain", "img_old_document"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch-size", type=int, default=2048, help="rows sent to vLLM per call")
    ap.add_argument("--shard", default="0/1", help="K/N: run every N-th input file starting at K (one per GPU)")
    ap.add_argument("--max-model-len", type=int, default=16384)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    ap.add_argument("--source-dataset-sha", default="6a4b2d6785399357b46af6c989173ba3d9e9be8e")
    args = ap.parse_args()

    from vllm import LLM, SamplingParams

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    files = sorted(Path(args.bench).glob("*.parquet"))
    llm = LLM(model=MODEL, revision=MODEL_REVISION, trust_remote_code=True, max_model_len=args.max_model_len,
              gpu_memory_utilization=args.gpu_memory_utilization, limit_mm_per_prompt={"image": 1},
              enforce_eager=False)
    params = SamplingParams(temperature=TEMPERATURE, top_p=TOP_P, max_tokens=MAX_TOKENS)
    entry = {"model_id": MODEL, "model_name": "Qianfan-OCR", "column_name": "markdown",
             "timestamp": datetime.now().isoformat(), "prompt_mode": "ocr", "think": False,
             "temperature": TEMPERATURE, "max_tokens": MAX_TOKENS}
    t0, total = time.time(), 0

    k, n = (int(x) for x in args.shard.split("/"))
    files = [f for i, f in enumerate(files) if i % n == k]

    def flush(group):
        """OCR a group of files in one vLLM call (vLLM batches internally), then write each file."""
        tables = [pq.read_table(f) for f in group]
        msgs = [make_message(im["bytes"]) for t in tables for im in t.column(args.image_column).to_pylist()]
        texts = [o.outputs[0].text.strip() for o in llm.chat(msgs, params, use_tqdm=False)]
        pos = 0
        for f, t in zip(group, tables):
            part = texts[pos:pos + t.num_rows]
            pos += t.num_rows
            t = t.append_column("markdown", pa.array(part, pa.string()))
            t = t.append_column("inference_info", pa.array([json.dumps([entry])] * len(part), pa.string()))
            pq.write_table(t, out / f.name)
            print(f"{f.name}: {len(part)} rows, {time.time() - t0:.0f} s", flush=True)
        return len(texts)

    group, rows = [], 0
    for f in files:
        if (out / f.name).exists():  # resume
            total += pq.ParquetFile(out / f.name).metadata.num_rows
            continue
        group.append(f)
        rows += pq.ParquetFile(f).metadata.num_rows
        if rows >= args.batch_size:
            total += flush(group)
            group, rows = [], 0
    if group:
        total += flush(group)

    meta = {"input_dataset": "cis-lmu/GlotOCR-bench", "dataset_config": out.name, "split": "test",
            "image_column": args.image_column, "output_column": "markdown", "shuffle": False,
            "max_samples": None, "batch_size": args.batch_size, "max_tokens": MAX_TOKENS,
            "max_model_len": args.max_model_len, "gpu_memory_utilization": args.gpu_memory_utilization,
            "temperature": TEMPERATURE, "top_p": TOP_P, "task": "ocr", "prompt_mode": "ocr", "think": False,
            "prompt": PROMPT, "total_samples": total, "model": MODEL,
            "model_revision": MODEL_REVISION, "model_parameters": "4.7B",
            "processing_time_minutes": round((time.time() - t0) / 60, 1),
            "source_dataset_sha": args.source_dataset_sha,
            "pipeline": "github.com/cisnlp/GlotOCR-bench evaluation/ocr", "script": "qianfan.py",
            "created_at": datetime.now().isoformat()}
    meta["shard"] = args.shard
    name = "_run_metadata.json" if n == 1 else f"_run_metadata.shard{k}of{n}.json"
    (out / name).write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
