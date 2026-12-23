"""Run Tesseract 5 on GlotOCR Bench.

Each sample is read with the tessdata_best script model of its script (the benchmark's `script` column).
Scripts without a Tesseract model are read with the Latin model. Unlike the other evaluated systems,
Tesseract is therefore told the script of every image.

Output: one parquet file per input file, with the input columns except the images, plus
`markdown` (Tesseract's text) and `tesseract_model`, ready for evaluation/metrics.

Usage:
    python tesseract.py --bench path/to/GlotOCR-bench/v1.0 --tessdata path/to/tessdata_best/script \
        --image-column img_plain --out tesseract+img_plain
"""

import argparse
import json
import os
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

# ISO 15924 code -> tessdata_best/script model(s); every other script uses FALLBACK
SCRIPT_MODELS = {
    "Arab": "Arabic", "Armn": "Armenian", "Beng": "Bengali", "Cans": "Canadian_Aboriginal", "Cher": "Cherokee",
    "Cyrl": "Cyrillic", "Deva": "Devanagari", "Ethi": "Ethiopic", "Geor": "Georgian", "Grek": "Greek",
    "Gujr": "Gujarati", "Guru": "Gurmukhi", "Hani": "HanS+HanT", "Hang": "Hangul", "Hebr": "Hebrew",
    "Jpan": "Japanese", "Knda": "Kannada", "Khmr": "Khmer", "Laoo": "Lao", "Latn": "Latin",
    "Mlym": "Malayalam", "Mymr": "Myanmar", "Orya": "Oriya", "Sinh": "Sinhala", "Syrc": "Syriac",
    "Taml": "Tamil", "Telu": "Telugu", "Thaa": "Thaana", "Thai": "Thai", "Tibt": "Tibetan",
}
FALLBACK = "Latin"
PSM = 6  # one uniform block of text


def model_for(script):
    return SCRIPT_MODELS.get(script, FALLBACK)


def ocr(image_bytes, model, tessdata, timeout):
    """Tesseract text of one image (PNG/JPEG bytes); empty on error or timeout."""
    cmd = ["tesseract", "stdin", "stdout", "-l", model, "--psm", str(PSM), "--tessdata-dir", tessdata]
    try:
        r = subprocess.run(cmd, input=image_bytes, capture_output=True, timeout=timeout,
                           env={**os.environ, "OMP_THREAD_LIMIT": "1"})
        return r.stdout.decode("utf-8", errors="replace")
    except subprocess.TimeoutExpired:
        return ""


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bench", required=True, help="folder with the benchmark parquet files")
    ap.add_argument("--tessdata", required=True, help="folder with the tessdata_best script/*.traineddata")
    ap.add_argument("--image-column", default="img_plain", choices=["img_plain", "img_old_document"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--timeout", type=float, default=120, help="seconds per image")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    files = sorted(Path(args.bench).glob("*.parquet"))
    version = subprocess.run(["tesseract", "--version"], capture_output=True, text=True).stdout.splitlines()[0]
    t0 = time.time()
    total = 0

    with ThreadPoolExecutor(args.workers) as pool:
        for f in files:
            target = out / f.name
            if target.exists():  # resume
                total += pq.ParquetFile(target).metadata.num_rows
                continue
            table = pq.read_table(f)
            rows = table.drop([c for c in ("img_plain", "img_old_document") if c in table.column_names]).to_pylist()
            images = table.column(args.image_column).to_pylist()
            models = [model_for(r["script"]) for r in rows]
            texts = list(pool.map(lambda x: ocr(x[0]["bytes"], x[1], args.tessdata, args.timeout), zip(images, models)))
            for r, m, t in zip(rows, models, texts):
                r["markdown"] = t
                r["tesseract_model"] = m
            pq.write_table(pa.Table.from_pylist(rows), target)
            total += len(rows)
            print(f"{f.name}: {len(rows)} rows, model {models[0]}, {time.time() - t0:.0f} s", flush=True)

    meta = {"engine": version, "models": "tessdata_best script models", "script_models": SCRIPT_MODELS,
            "fallback": FALLBACK, "psm": PSM, "image_column": args.image_column, "total_samples": total,
            "processing_time_minutes": round((time.time() - t0) / 60, 1)}
    (out / "_run_metadata.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
