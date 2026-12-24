# /// script
# requires-python = ">=3.10,<3.13"
# dependencies = [
#     "manga-ocr==0.1.14",
#     "pyarrow",
#     "pillow",
# ]
# ///
"""Run manga-ocr (kha-white/manga-ocr-base) on the Japanese files of GlotOCR Bench (CPU).

manga-ocr reads Japanese only, so it runs on Jpan and is scored on Jpan only. The whole image is
one input, as in manga-ocr's own use (a text box in, one string out).

Usage:
    uv run manga.py --bench path/to/GlotOCR-bench/v1.0 --image-column img_plain --out manga-ocr+img_plain
"""

import argparse
import io
import json
import time
from datetime import datetime
from pathlib import Path

SCRIPTS = ["Jpan"]


def main():
    import pyarrow as pa
    import pyarrow.parquet as pq
    from huggingface_hub import HfApi
    from manga_ocr import MangaOcr
    from PIL import Image
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", required=True)
    ap.add_argument("--image-column", default="img_plain")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    revision = HfApi().model_info("kha-white/manga-ocr-base").sha
    mocr = MangaOcr(pretrained_model_name_or_path="kha-white/manga-ocr-base", force_cpu=True)
    t0, total = time.time(), 0
    for f in sorted(Path(args.bench).glob("*.parquet")):
        if f.name.split("_")[0] not in SCRIPTS:
            continue
        t = pq.read_table(f)
        texts = [mocr(Image.open(io.BytesIO(im["bytes"])).convert("RGB")) for im in t.column(args.image_column).to_pylist()]
        entry = {"model_id": "kha-white/manga-ocr-base", "model_name": "manga-ocr 0.1.14", "revision": revision,
                 "column_name": "markdown", "task": "ocr", "timestamp": datetime.now().isoformat()}
        keep = [c for c in t.column_names if not c.startswith("img_")]
        o = t.select(keep).append_column("markdown", pa.array(texts, pa.string())) \
            .append_column("inference_info", pa.array([json.dumps([entry])] * len(texts), pa.string()))
        pq.write_table(o, out / f.name); total += len(texts)
        print(f"{f.name}: {len(texts)} rows", flush=True)
    meta = {"input_dataset": "cis-lmu/GlotOCR-bench", "dataset_config": out.name, "split": "test",
            "image_column": args.image_column, "output_column": "markdown", "task": "ocr", "scripts": SCRIPTS,
            "total_samples": total, "model": "kha-white/manga-ocr-base", "model_revision": revision,
            "engine": "manga-ocr 0.1.14", "processing_time_minutes": round((time.time() - t0) / 60, 1),
            "source_dataset_sha": "6a4b2d6785399357b46af6c989173ba3d9e9be8e",
            "pipeline": "github.com/cisnlp/GlotOCR-bench evaluation/ocr", "script": "manga.py",
            "created_at": datetime.now().isoformat()}
    (out / "_run_metadata.json").write_text(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
