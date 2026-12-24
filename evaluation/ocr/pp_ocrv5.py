"""Run PaddleOCR PP-OCRv5 on GlotOCR Bench (CPU), each script with its PP-OCRv5 recognition model.

PP-OCRv5 is told the script of each image, like Tesseract and EasyOCR:
- Latn, Cyrl, Arab, Deva, Grek, Taml, Telu, Thai and Hang use their PP-OCRv5 script models
  (latin_, cyrillic_, arabic_, devanagari_, el_, ta_, te_, th_, korean_PP-OCRv5_mobile_rec);
- Hani, Jpan and Bopo use PP-OCRv5_server_rec (Chinese, Japanese, English);
- scripts without a model use the Latin model.
Detection is PP-OCRv5_server_det for every script. Output: the recognized lines in PaddleOCR's
order, one per line.

Run with a Python that has paddlepaddle-gpu==3.4.0, paddleocr==3.8.0 and paddlex[ocr]==3.8.0
(the packages of the uv-scripts/ocr paddleocr image), plus pyarrow:
    python pp_ocrv5.py --bench path/to/GlotOCR-bench/v1.0 --image-column img_plain \
        --out pp-ocrv5+img_plain [--workers 90]
"""

import argparse
import io
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path

DET = "PP-OCRv5_server_det"
REC = {"Latn": "latin", "Cyrl": "cyrillic", "Arab": "arabic", "Deva": "devanagari", "Grek": "el",
       "Taml": "ta", "Telu": "te", "Thai": "th", "Hang": "korean"}
SERVER = {"Hani", "Jpan", "Bopo"}
FALLBACK = "Latn"


def rec_model(script):
    if script in SERVER:
        return "PP-OCRv5_server_rec"
    return f"{REC.get(script, REC[FALLBACK])}_PP-OCRv5_mobile_rec"


_ocr = {}


def ocr(job):
    import numpy as np
    from PIL import Image
    script, png = job
    name = rec_model(script)
    if name not in _ocr:
        from paddleocr import PaddleOCR
        _ocr[name] = PaddleOCR(text_detection_model_name=DET, text_recognition_model_name=name,
                               use_doc_orientation_classify=False, use_doc_unwarping=False,
                               use_textline_orientation=False, device="cpu", cpu_threads=1,
                               enable_mkldnn=False)  # oneDNN fails on PP-OCRv5 in paddle 3.4.0
    img = np.array(Image.open(io.BytesIO(png)).convert("RGB"))[:, :, ::-1]  # BGR, as cv2 reads it
    res = _ocr[name].predict(img)
    lines = [t for r in res for t in r["rec_texts"]]
    return "\n".join(lines), name


def main():
    import pyarrow as pa
    import pyarrow.parquet as pq
    os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", required=True)
    ap.add_argument("--image-column", default="img_plain")
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--shard", default="0/1")
    args = ap.parse_args()
    k, n = (int(x) for x in args.shard.split("/"))
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)

    from paddleocr import PaddleOCR  # download every model once, before the workers start
    for name in sorted({rec_model(s) for s in list(REC) + list(SERVER)}):
        PaddleOCR(text_detection_model_name=DET, text_recognition_model_name=name,
                  use_doc_orientation_classify=False, use_doc_unwarping=False,
                  use_textline_orientation=False, device="cpu", enable_mkldnn=False)

    files = sorted(Path(args.bench).glob("*.parquet"))[k::n]
    t0 = time.time(); total = 0
    with ProcessPoolExecutor(args.workers) as pool:
        for f in files:
            target = out / f.name
            if target.exists():
                continue
            t = pq.read_table(f)
            rows = t.select(["script", args.image_column]).to_pylist()
            t1 = time.time()
            res = list(pool.map(ocr, [(r["script"], r[args.image_column]["bytes"]) for r in rows], chunksize=1))
            ts = datetime.now().isoformat()
            info = [json.dumps([{"model_id": "PaddlePaddle/PP-OCRv5", "model_name": "PP-OCRv5 (paddleocr 3.8.0)",
                                 "det_model": DET, "rec_model": name, "column_name": "markdown",
                                 "task": "ocr", "timestamp": ts}]) for _, name in res]
            keep = [c for c in t.column_names if not c.startswith("img_")]
            o = t.select(keep).append_column("markdown", pa.array([m for m, _ in res], pa.string())) \
                .append_column("inference_info", pa.array(info, pa.string()))
            pq.write_table(o, target)
            total += len(res)
            print(f"{f.name}: {len(res)} rows, {time.time() - t1:.0f} s", flush=True)
    meta = {"input_dataset": "cis-lmu/GlotOCR-bench", "dataset_config": out.name, "split": "test",
            "image_column": args.image_column, "output_column": "markdown", "task": "ocr",
            "total_samples": total, "model": "PaddlePaddle/PP-OCRv5", "engine": "paddleocr 3.8.0, paddlepaddle 3.4.0",
            "det_model": DET, "rec_models": {s: rec_model(s) for s in list(REC) + sorted(SERVER)},
            "fallback": FALLBACK, "workers": args.workers,
            "processing_time_minutes": round((time.time() - t0) / 60, 1),
            "source_dataset_sha": "6a4b2d6785399357b46af6c989173ba3d9e9be8e",
            "pipeline": "github.com/cisnlp/GlotOCR-bench evaluation/ocr", "script": "pp_ocrv5.py",
            "shard": args.shard, "created_at": datetime.now().isoformat()}
    name = "_run_metadata.json" if n == 1 else f"_run_metadata.shard{k}of{n}.json"
    (out / name).write_text(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
