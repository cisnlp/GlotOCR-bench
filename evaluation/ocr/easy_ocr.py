# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "easyocr==1.7.2",
#     "torch<2.9",
#     "pyarrow",
#     "pillow",
# ]
# ///
"""Run EasyOCR on GlotOCR Bench (CPU).

EasyOCR is told the script of each image, like Tesseract:
- each script with an EasyOCR model uses that model with all of its languages enabled (the
  language list sets the allowed characters);
- Hani uses Simplified Chinese for cmn and wuu and Traditional Chinese for the other languages
  (EasyOCR cannot load both at once);
- scripts without a model use the Latin model. Tamil does too: the Tamil weights of EasyOCR
  1.7.2 do not match its own model config (143 vs 127 classes) and fail to load.
Output text: EasyOCR's paragraphs (paragraph=True), one per line.

Usage:
    uv run easy_ocr.py --bench path/to/GlotOCR-bench/v1.0 --image-column img_plain \
        --out easyocr+img_plain [--workers 90] [--shard K/N]
"""

import argparse
import io
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path

VERSION = "1.7.2"
FALLBACK = "Latn"


def languages(script, language):
    from easyocr import config as c
    groups = {"Latn": c.latin_lang_list, "Cyrl": c.cyrillic_lang_list, "Arab": c.arabic_lang_list,
              "Deva": c.devanagari_lang_list, "Beng": c.bengali_lang_list}
    if script in groups:  # some listed languages ship no character file: skip them
        chars = Path(c.__file__).parent / "character"
        return sorted({x for x in groups[script] if (chars / f"{x}_char.txt").exists()} | {"en"})
    if script == "Hani":
        return ["ch_sim", "en"] if language.split("_")[0] in ("cmn", "wuu") else ["ch_tra", "en"]
    one = {"Thai": "th", "Jpan": "ja", "Hang": "ko", "Telu": "te", "Knda": "kn"}
    if script in one:
        return [one[script], "en"]
    return languages(FALLBACK, language)


SCRIPTS = ["Latn", "Cyrl", "Arab", "Deva", "Beng", "Thai", "Jpan", "Hang", "Telu", "Knda", "Hani"]
_readers = {}


def ocr(job):
    import easyocr
    import torch
    from PIL import Image
    torch.set_num_threads(1)
    script, language, png = job
    langs = tuple(languages(script, language))
    if langs not in _readers:
        _readers[langs] = easyocr.Reader(list(langs), gpu=False, verbose=False, download_enabled=False)
    img = Image.open(io.BytesIO(png)).convert("RGB")
    import numpy as np
    lines = _readers[langs].readtext(np.array(img), detail=0, paragraph=True)
    return "\n".join(lines), "+".join(langs) if script in SCRIPTS else "+".join(langs) + " (fallback)"


def main():
    import pyarrow as pa
    import pyarrow.parquet as pq
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", required=True)
    ap.add_argument("--image-column", default="img_plain")
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--shard", default="0/1")
    args = ap.parse_args()
    k, n = (int(x) for x in args.shard.split("/"))
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)

    import easyocr  # download every model once, before the workers start
    for s in SCRIPTS + ["Hani-trad"]:
        langs = languages("Hani", "yue_Hani") if s == "Hani-trad" else languages(s, "cmn_Hani")
        easyocr.Reader(langs, gpu=False, verbose=False)

    files = sorted(Path(args.bench).glob("*.parquet"))[k::n]
    t0 = time.time(); total = 0
    with ProcessPoolExecutor(args.workers) as pool:
        for f in files:
            target = out / f.name
            if target.exists():
                continue
            t = pq.read_table(f)
            rows = t.select(["script", "language", args.image_column]).to_pylist()
            jobs = [(r["script"], r["language"], r[args.image_column]["bytes"]) for r in rows]
            t1 = time.time()
            res = list(pool.map(ocr, jobs, chunksize=1))
            ts = datetime.now().isoformat()
            info = [json.dumps([{"model_id": "JaidedAI/EasyOCR", "model_name": f"EasyOCR {VERSION}",
                                 "languages": lang, "column_name": "markdown", "task": "ocr",
                                 "paragraph": True, "timestamp": ts}]) for _, lang in res]
            keep = [c for c in t.column_names if not c.startswith("img_")]
            o = t.select(keep).append_column("markdown", pa.array([m for m, _ in res], pa.string())) \
                .append_column("inference_info", pa.array(info, pa.string()))
            pq.write_table(o, target)
            total += len(res)
            print(f"{f.name}: {len(res)} rows, {time.time() - t1:.0f} s", flush=True)
    meta = {"input_dataset": "cis-lmu/GlotOCR-bench", "dataset_config": out.name, "split": "test",
            "image_column": args.image_column, "output_column": "markdown", "task": "ocr",
            "total_samples": total, "model": "JaidedAI/EasyOCR", "engine": f"easyocr {VERSION}",
            "fallback": FALLBACK, "paragraph": True, "workers": args.workers,
            "processing_time_minutes": round((time.time() - t0) / 60, 1),
            "source_dataset_sha": "6a4b2d6785399357b46af6c989173ba3d9e9be8e",
            "pipeline": "github.com/cisnlp/GlotOCR-bench evaluation/ocr", "script": "easy_ocr.py",
            "shard": args.shard, "created_at": datetime.now().isoformat()}
    name = "_run_metadata.json" if n == 1 else f"_run_metadata.shard{k}of{n}.json"
    (out / name).write_text(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
