# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "transformers==5.27.1",
#     "torch",
#     "torchvision",
#     "accelerate",
#     "pyarrow",
#     "pillow",
#     "huggingface-hub",
# ]
# ///
"""Run BDRC's Tibetan OCR model (Yigdzin 1, BDRC/tibetan-ocr) on the Tibetan files of GlotOCR Bench.

Follows the model card's transformers recipe: its prompt, greedy decoding, 4096 new tokens and the
sequential image-token regime (mm_token_type_ids set to zero). One image per call.

    uv run bdrc_tibetan.py --bench BENCH_DIR --out runs/bdrc-tibetan-ocr+img_plain
"""
import argparse
import json
import time
from datetime import datetime
from pathlib import Path

MODEL = "BDRC/tibetan-ocr"
PROMPT = "Extract all Tibetan text. Preserve line breaks."
MAX_TOKENS = 4096
SCRIPTS = ["Tibt"]


def main():
    import io
    import pyarrow as pa
    import pyarrow.parquet as pq
    import torch
    from huggingface_hub import HfApi
    from PIL import Image
    from transformers import AutoModelForImageTextToText, AutoProcessor

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bench", required=True)
    ap.add_argument("--image-column", default="img_plain", choices=["img_plain", "img_old_document"])
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    revision = HfApi().model_info(MODEL).sha
    processor = AutoProcessor.from_pretrained(MODEL, revision=revision)
    model = AutoModelForImageTextToText.from_pretrained(MODEL, revision=revision, dtype="bfloat16", device_map="cuda")
    messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": PROMPT}]}]
    prompt = processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
    entry = {"model_id": MODEL, "model_name": "BDRC Tibetan OCR (Yigdzin 1)", "revision": revision,
             "column_name": "markdown", "timestamp": datetime.now().isoformat(), "task": "ocr",
             "temperature": 0.0, "max_tokens": MAX_TOKENS}
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    files = [f for f in sorted(Path(args.bench).glob("*.parquet")) if f.name.split("_")[0] in SCRIPTS]
    t0, total = time.time(), 0
    for f in files:
        t = pq.read_table(f)
        texts = []
        for im in t.column(args.image_column).to_pylist():
            image = Image.open(io.BytesIO(im["bytes"])).convert("RGB")
            inputs = processor(text=[prompt], images=[image], return_tensors="pt").to("cuda")
            inputs["mm_token_type_ids"] = torch.zeros_like(inputs["input_ids"])  # sequential regime (card)
            with torch.no_grad():
                o = model.generate(**inputs, do_sample=False, max_new_tokens=MAX_TOKENS)
            texts.append(processor.batch_decode(o[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0].strip())
        keep = [c for c in t.column_names if not c.startswith("img_")]
        o = t.select(keep).append_column("markdown", pa.array(texts, pa.string())) \
            .append_column("inference_info", pa.array([json.dumps([entry])] * len(texts), pa.string()))
        pq.write_table(o, out / f.name)
        total += len(texts)
        print(f"{f.name}: {len(texts)} rows, {time.time() - t0:.0f} s", flush=True)
    meta = {"input_dataset": "cis-lmu/GlotOCR-bench", "dataset_config": out.name, "split": "test",
            "image_column": args.image_column, "output_column": "markdown", "task": "ocr", "batch_size": 1,
            "max_tokens": MAX_TOKENS, "temperature": 0.0, "prompt": PROMPT, "scripts": SCRIPTS,
            "total_samples": total, "model": MODEL, "model_revision": revision, "model_parameters": "0.8B",
            "processing_time_minutes": round((time.time() - t0) / 60, 1),
            "source_dataset_sha": "6a4b2d6785399357b46af6c989173ba3d9e9be8e",
            "pipeline": "github.com/cisnlp/GlotOCR-bench evaluation/ocr", "script": "bdrc_tibetan.py",
            "created_at": datetime.now().isoformat()}
    (out / "_run_metadata.json").write_text(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
