# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "vllm==0.11.0",
#     "transformers>=4.56,<5",
#     "pyarrow",
#     "pillow",
# ]
# ///
"""Run CHURRO (stanford-oval/churro-3B) on GlotOCR Bench with vLLM.

CHURRO is not in uv-scripts/ocr. This script follows uv-scripts/ocr/glm-ocr-v2.py (vLLM offline chat,
`markdown` and `inference_info` columns, `_run_metadata.json`) and uses CHURRO's own settings from
github.com/stanford-oval/Churro (commit 23c3ac6):
- system message "Transcribe the entirety of this historical document to XML format.", no user text;
- image as RGB, shrunk to fit 2500 x 2500 (prepare_ocr_image);
- greedy decoding and repetition penalty 1.05, as in the model's generation_config.json.
New tokens are capped at 8,192, as in uv-scripts/ocr (CHURRO's default is 25,000). Decoding is greedy, so
only outputs that would run longer change; on the first 2,134 benchmark images 6% ran past 20,000
characters (repetition loops), and these held up whole batches.
`markdown` keeps CHURRO's raw XML. evaluation/metrics flattens it with CHURRO's
extract_actual_text_from_xml (configs.extract_churro).

Output: one parquet file per input file, with all input columns plus `markdown` and `inference_info`.

Usage:
    uv run churro.py --bench path/to/GlotOCR-bench/v1.0 --image-column img_plain --out churro-3b+img_plain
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

MODEL = "stanford-oval/churro-3B"
MODEL_REVISION = "ca2150ea465d5a3d67818c50e234b9422619c75d"
SYSTEM_PROMPT = "Transcribe the entirety of this historical document to XML format."
MAX_IMAGE_DIM = 2500
MAX_TOKENS = 8_192
TEMPERATURE = 0.0  # generation_config.json has 1e-6 (greedy); vLLM raises values below 0.01 to 0.01
REPETITION_PENALTY = 1.05


def make_message(image_bytes):
    img = Image.open(io.BytesIO(image_bytes))
    if img.width > MAX_IMAGE_DIM or img.height > MAX_IMAGE_DIM:
        s = min(MAX_IMAGE_DIM / img.width, MAX_IMAGE_DIM / img.height)
        img = img.resize((max(1, int(img.width * s)), max(1, int(img.height * s))), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="PNG")
    uri = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": [{"type": "image_url", "image_url": {"url": uri}}]},
    ]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bench", required=True, help="folder with the benchmark parquet files")
    ap.add_argument("--image-column", default="img_plain", choices=["img_plain", "img_old_document"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch-size", type=int, default=2048, help="rows sent to vLLM per call")
    ap.add_argument("--shard", default="0/1", help="K/N: run every N-th input file starting at K (one per GPU)")
    ap.add_argument("--max-model-len", type=int, default=32768)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.9)
    ap.add_argument("--source-dataset-sha", default="6a4b2d6785399357b46af6c989173ba3d9e9be8e")
    args = ap.parse_args()

    from vllm import LLM, SamplingParams

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    files = sorted(Path(args.bench).glob("*.parquet"))
    llm = LLM(model=MODEL, revision=MODEL_REVISION, max_model_len=args.max_model_len,
              gpu_memory_utilization=args.gpu_memory_utilization, limit_mm_per_prompt={"image": 1})
    params = SamplingParams(temperature=TEMPERATURE, repetition_penalty=REPETITION_PENALTY, max_tokens=MAX_TOKENS)
    entry = {"model_id": MODEL, "model_name": "CHURRO", "column_name": "markdown",
             "timestamp": datetime.now().isoformat(), "task": "ocr", "temperature": TEMPERATURE,
             "repetition_penalty": REPETITION_PENALTY, "max_tokens": MAX_TOKENS}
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
            "temperature": TEMPERATURE, "repetition_penalty": REPETITION_PENALTY, "task": "ocr",
            "system_prompt": SYSTEM_PROMPT, "total_samples": total, "model": MODEL,
            "model_revision": MODEL_REVISION, "model_parameters": "3B",
            "processing_time_minutes": round((time.time() - t0) / 60, 1),
            "source_dataset_sha": args.source_dataset_sha,
            "pipeline": "github.com/cisnlp/GlotOCR-bench evaluation/ocr", "script": "churro.py",
            "created_at": datetime.now().isoformat()}
    meta["shard"] = args.shard
    name = "_run_metadata.json" if n == 1 else f"_run_metadata.shard{k}of{n}.json"
    (out / name).write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
