# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "surya-ocr==0.23.0",
#     "vllm==0.20.1",
#     "transformers==5.12.1",
#     "datasets>=3.1.0,<5.1",
#     "huggingface-hub",
#     "pillow",
#     "toolz",
#     "tqdm",
#     "beautifulsoup4",
#     "pyarrow",
# ]
# [tool.uv]
# # surya-ocr 0.23.0 pins opencv 4.11; vLLM 0.20.1 needs >=4.13 (the uv-script image installs them separately)
# override-dependencies = ["opencv-python-headless>=4.13.0"]
# # transformers: surya-ocr needs >=5.12.1; newer releases break vLLM 0.20.1 Qwen3-VL profiling
# ///
"""Run Surya OCR 2 (datalab-to/surya-ocr-2) on GlotOCR Bench with uv-scripts/ocr/surya-ocr.py.

The uv-script does the work: Surya's own prompts, image scaling and HTML parsing on vLLM 0.20.1
(the version its image pins), task "ocr" (full page), plain text in `markdown`. This wrapper only
changes input and output: it feeds the benchmark parquet files and writes one parquet file per input
file to disk (the uv-script reads a Hub dataset and uploads to the Hub). The `surya_blocks` column is
dropped to match the other runs.

Get the uv-script at the pinned commit:
    hf download uv-scripts/ocr surya-ocr.py --repo-type dataset --revision 7eff9fb9ce571dc0d5d437356372f223f47295f4

Usage:
    uv run surya_ocr2.py --uv-script surya-ocr.py --bench path/to/GlotOCR-bench/v1.0 --image-column img_plain \
        --out surya-ocr-2+img_plain [--shard K/N]
"""

import argparse
import importlib.util
import json
import sys
import time
from datetime import datetime
from pathlib import Path

UV_SCRIPTS_COMMIT = "7eff9fb9ce571dc0d5d437356372f223f47295f4"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--uv-script", required=True, help="path to uv-scripts/ocr/surya-ocr.py")
    ap.add_argument("--bench", required=True)
    ap.add_argument("--image-column", default="img_plain", choices=["img_plain", "img_old_document"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--shard", default="0/1", help="K/N: run every N-th input file starting at K (one per GPU)")
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--source-dataset-sha", default="6a4b2d6785399357b46af6c989173ba3d9e9be8e")
    args = ap.parse_args()

    import datasets
    import pyarrow.parquet as pq

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    k, n = (int(x) for x in args.shard.split("/"))
    files = [f for i, f in enumerate(sorted(Path(args.bench).glob("*.parquet"))) if i % n == k]
    files = [f for f in files if not (out / f.name).exists()]  # resume
    sizes = [pq.ParquetFile(f).metadata.num_rows for f in files]
    if not files:
        print("nothing to do")
        return
    ds = datasets.load_dataset("parquet", data_files=[str(f) for f in files], split="train")
    assert len(ds) == sum(sizes)

    spec = importlib.util.spec_from_file_location("surya_uv", args.uv_script)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.load_dataset = lambda *a, **kw: ds  # input: the benchmark files

    def save(self, *a, **kw):  # output: one parquet file per input file
        self = self.remove_columns([c for c in ("surya_blocks",) if c in self.column_names])
        # The uv-script writes an error marker per row when generation fails: stop on that.
        bad = sum(m == "[SURYA GENERATE ERROR]" for m in self["markdown"])
        if bad:
            sys.exit(f"{bad} of {len(self)} rows failed to generate")
        pos = 0
        for f, m in zip(files, sizes):
            self.select(range(pos, pos + m)).to_parquet(str(out / f.name))
            pos += m
            print(f"{f.name}: {m} rows", flush=True)

    datasets.Dataset.push_to_hub = save
    mod.DatasetCard.push_to_hub = lambda *a, **kw: None

    t0 = time.time()
    mod.main(input_dataset="cis-lmu/GlotOCR-bench", output_dataset="local", task="ocr",
             image_column=args.image_column, batch_size=args.batch_size)
    meta = {"input_dataset": "cis-lmu/GlotOCR-bench", "dataset_config": out.name, "split": "test",
            "image_column": args.image_column, "output_column": "markdown", "task": "ocr",
            "batch_size": args.batch_size, "total_samples": sum(sizes), "model": mod.DEFAULT_MODEL,
            "model_parameters": "0.65B", "processing_time_minutes": round((time.time() - t0) / 60, 1),
            "source_dataset_sha": args.source_dataset_sha, "pipeline": "uv-scripts/ocr",
            "script": "surya-ocr.py", "uv_scripts_commit": UV_SCRIPTS_COMMIT,
            "wrapper": "github.com/cisnlp/GlotOCR-bench evaluation/ocr/surya_ocr2.py", "shard": args.shard,
            "created_at": datetime.now().isoformat()}
    name = "_run_metadata.json" if n == 1 else f"_run_metadata.shard{k}of{n}.json"
    (out / name).write_text(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
