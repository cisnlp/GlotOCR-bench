# /// script
# requires-python = ">=3.10,<3.13"
# dependencies = [
#     "kraken==7.3",
#     "pyarrow",
#     "pillow",
# ]
# ///
"""Run Kraken on GlotOCR Bench (CPU), each script with its own model.

Kraken has no general model. Each script below uses the most specific public model from the
Kraken model repository (Zenodo). Lines come from Kraken's box segmenter on the nlbin-binarized
image: the baseline segmenter (blla) finds no lines in most of these short images. Scripts
without a model are not run and are not scored.

    Latn  McCATMuS (Zenodo 13788177), handwritten, printed and typewritten documents, 16th-21st c.
    Arab  OpenITI Arabic-script base model (Zenodo 7050270), printed
    Grek  CLLG polytonic Greek (Zenodo 23999544)
    Hebr  BiblIA medieval Hebrew manuscripts (Zenodo 5468286)
    Syrc  vocalized East Syriac print, Mosul Peshitta (Zenodo 24615674)
    Jpan  Kuzushiji, historical Japanese (Zenodo 13942714)

The multilingual PP-OCRv6 Kraken models (Zenodo 21788410) need an unreleased Kraken branch
(feature/ppocrv6_rec) and do not load in Kraken 7.3, so they are not used.

Usage:
    uv run kraken_ocr.py --models path/to/kraken_models --bench path/to/GlotOCR-bench/v1.0 \
        --image-column img_plain --out kraken+img_plain [--workers 90]
"""

import argparse
import io
import json
import os
import time
import unicodedata
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path

MODELS = {  # script -> (folder, file, Zenodo record)
    "Latn": ("latn_mccatmus", "McCATMuS_nfd_nofix_V1.mlmodel", "13788177"),
    "Arab": ("arab_openiti", "all_arabic_scripts.mlmodel", "7050270"),
    "Grek": ("grek_cllg", "CLLG - 3.safetensors", "23999544"),
    "Hebr": ("hebr_medieval", "BiblIA_01.mlmodel", "5468286"),
    "Syrc": ("syrc_eastsyriac", "mosul_east_syriac.safetensors", "24615674"),
    "Jpan": ("jpan_kuzushiji", "kuzushiji-on-chat-version-0.9.mlmodel", "13942714"),
}
RTL = {"Arab", "Hebr", "Syrc"}

_nets = {}
ROOT = None


def ocr(job):
    import torch
    from kraken import binarization, pageseg
    from kraken.configs import RecognitionInferenceConfig
    from kraken.tasks import RecognitionTaskModel
    from PIL import Image
    torch.set_num_threads(1)
    script, png = job
    folder, fname, _ = MODELS[script]
    if script not in _nets:
        _nets[script] = RecognitionTaskModel.load_model(str(Path(ROOT) / folder / fname))
    im = Image.open(io.BytesIO(png)).convert("RGB")
    try:
        seg = pageseg.segment(binarization.nlbin(im), text_direction="horizontal-rl" if script in RTL else "horizontal-lr")
        lines = [r.prediction for r in _nets[script].predict(im, seg, RecognitionInferenceConfig())]
    except Exception as e:  # a page Kraken cannot segment gives empty text
        return "", f"{type(e).__name__}: {e}"[:200]
    return unicodedata.normalize("NFC", "\n".join(lines)), None


def init(root):
    global ROOT
    ROOT = root


def main():
    import pyarrow as pa
    import pyarrow.parquet as pq
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", required=True)
    ap.add_argument("--bench", required=True)
    ap.add_argument("--image-column", default="img_plain")
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--scripts", default=",".join(MODELS))
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    scripts = args.scripts.split(",")
    files = [f for f in sorted(Path(args.bench).glob("*.parquet")) if f.name.split("_")[0] in scripts]
    t0 = time.time(); total = 0; errors = 0
    with ProcessPoolExecutor(args.workers, initializer=init, initargs=(args.models,)) as pool:
        for f in files:
            target = out / f.name
            if target.exists():
                continue
            t = pq.read_table(f)
            rows = t.select(["script", args.image_column]).to_pylist()
            t1 = time.time()
            res = list(pool.map(ocr, [(r["script"], r[args.image_column]["bytes"]) for r in rows], chunksize=1))
            ts = datetime.now().isoformat()
            info = []
            for r, (_, err) in zip(rows, res):
                folder, fname, rec = MODELS[r["script"]]
                d = {"model_id": f"zenodo.org/records/{rec}", "model_name": f"Kraken 7.3 {fname}",
                     "column_name": "markdown", "task": "ocr", "segmenter": "pageseg box (nlbin)", "timestamp": ts}
                if err:
                    d["error"] = err
                info.append(json.dumps([d]))
            errors += sum(e is not None for _, e in res)
            keep = [c for c in t.column_names if not c.startswith("img_")]
            o = t.select(keep).append_column("markdown", pa.array([m for m, _ in res], pa.string())) \
                .append_column("inference_info", pa.array(info, pa.string()))
            pq.write_table(o, target)
            total += len(res)
            print(f"{f.name}: {len(res)} rows, {time.time() - t1:.0f} s", flush=True)
    meta = {"input_dataset": "cis-lmu/GlotOCR-bench", "dataset_config": out.name, "split": "test",
            "image_column": args.image_column, "output_column": "markdown", "task": "ocr",
            "total_samples": total, "segmentation_errors": errors, "engine": "kraken 7.3",
            "models": {s: f"zenodo.org/records/{m[2]} {m[1]}" for s, m in MODELS.items()},
            "scripts": scripts, "workers": args.workers, "output_normalization": "NFC",
            "processing_time_minutes": round((time.time() - t0) / 60, 1),
            "source_dataset_sha": "6a4b2d6785399357b46af6c989173ba3d9e9be8e",
            "pipeline": "github.com/cisnlp/GlotOCR-bench evaluation/ocr", "script": "kraken_ocr.py",
            "created_at": datetime.now().isoformat()}
    (out / "_run_metadata.json").write_text(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
