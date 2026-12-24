# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "vllm==0.30.0",
#     "pyarrow",
#     "pillow",
# ]
# ///
"""Run a vision-language model on GlotOCR Bench with vLLM, from a preset.

Each preset gives the model, its revision, the prompt and, for models made for one script, the
scripts to run. OCR models use the prompt of their model card. General VLMs use one plain OCR prompt
(GENERIC_PROMPT). Images are RGB PNG, greedy decoding, up to 8,192 new tokens.

Output: one parquet file per input file, without the image columns, plus `markdown` and
`inference_info`. Script-specific presets write only the files of their scripts.

vLLM versions: 0.30.0 (this header) for most presets. The Gemma 4, Qwen3.5, Qwen3.6 and Granite Docling V2
presets ran on vllm==0.35.0 (Granite also needs docling-core>=2.100.0). Qwen4-35B-A3B ran on the vLLM
nightly wheel of commit e4671562b8563fcb4f9a114a6b7d813376f6e303 (wheels.vllm.ai). Mistral Small 3.2 needs
transformers==5.10.4. Tensor parallel without GPU peer access: NCCL_P2P_DISABLE=1 and --disable-custom-all-reduce.

Usage:
    uv run vlm_ocr.py --preset typhoon-ocr-1.5 --bench path/to/GlotOCR-bench/v1.0 \
        --image-column img_plain --out typhoon-ocr-1.5+img_plain [--shard K/N]
"""

import argparse
import base64
import io
import json
import re
import time
from datetime import datetime
from pathlib import Path

GENERIC_PROMPT = "Extract all the text in this image, exactly as written. Return only the text."

TYPHOON_PROMPT = """Extract all text from the image.

Instructions:
- Only return the clean Markdown.
- Do not include any explanation or extra text.
- You must include all information on the page.

Formatting Rules:
- Tables: Render tables using <table>...</table> in clean HTML format.
- Equations: Render equations using LaTeX syntax with inline ($...$) and block ($$...$$).
- Images/Charts/Diagrams: Wrap any clearly defined visual areas (e.g. charts, diagrams, pictures) in:

<figure>
Describe the image's main elements (people, objects, text), note any contextual clues (place, event, culture), mention visible text and its meaning, provide deeper analysis when relevant (especially for financial charts, graphs, or documents), comment on style or architecture if relevant, then give a concise overall summary. Describe in Thai.
</figure>

- Page Numbers: Wrap page numbers in <page_number>...</page_number> (e.g., <page_number>14</page_number>).
- Checkboxes: Use ☐ for unchecked and ☑ for checked boxes."""

QARI_PROMPT = ("Below is the image of one page of a document, as well as some raw textual content that was "
               "previously extracted for it. Just return the plain text representation of this document as if "
               "you were reading it naturally. Do not hallucinate.")

# Chandra's "ocr" prompt (github.com/datalab-to/chandra, chandra/prompts.py)
_TAGS = ["math", "br", "i", "b", "u", "del", "sup", "sub", "table", "tr", "td", "p", "th", "div", "pre", "h1", "h2",
         "h3", "h4", "h5", "ul", "ol", "li", "input", "a", "span", "img", "hr", "tbody", "small", "caption", "strong",
         "thead", "big", "code", "chem"]
_ATTRS = ["class", "colspan", "rowspan", "display", "checked", "type", "border", "value", "style", "href", "alt",
          "align", "data-bbox", "data-label"]
CHANDRA_PROMPT = f"""OCR this image to HTML.

Only use these tags {_TAGS}, and these attributes {_ATTRS}.

Guidelines:
* Inline math: Surround math with <math>...</math> tags. Math expressions should be rendered in KaTeX-compatible LaTeX. Use display for block math.
* Tables: Use colspan and rowspan attributes to match table structure.
* Formatting: Maintain consistent formatting with the image, including spacing, indentation, subscripts/superscripts, and special characters.
* Images: Include a description of any images in the alt attribute of an <img> tag. Do not fill out the src property. Describe in detail inside the div tag. Also convert charts to high fidelity data, and convert diagrams to mermaid.
* Forms: Mark checkboxes and radio buttons properly.
* Text: join lines together properly into paragraphs using <p>...</p> tags.  Use <br> tags for line breaks within paragraphs, but only when absolutely necessary to maintain meaning.
* Chemistry: Use <chem>...</chem> tags for chemical formulas with reactive SMILES.
* Lists: Preserve indents and proper list markers.
* Use the simplest possible HTML structure that accurately represents the content of the block.
* Make sure the text is accurate and easy for a human to read and interpret.  Reading order should be correct and natural."""

# Xiaomi-OCR-0 card, "Task prompts" table, Document row
XIAOMI_PROMPT = ("Extract all information from the main body of the document image and represent it "
                 "in markdown format, ignoring headers and footers. Tables should be expressed in OTSL "
                 "format, formulas in the document should be represented using LATEX format, and the "
                 "parsing should be organized according to the reading order.")

# Gemma 4 card: thinking is off without <|think|>; the larger models still emit an empty
# "<|channel>thought\n<channel|>" block, removed after decoding. Highest image budget (1120) for OCR.
GEMMA4 = dict(llm_kw=dict(mm_processor_kwargs={"max_soft_tokens": 1120}), skip_special=False, post="gemma4")

PRESETS = {
    # made for one script: scored on that script only
    "typhoon-ocr-1.5": dict(model="typhoon-ai/typhoon-ocr1.5-2b", name="Typhoon OCR 1.5", params="2B",
                            prompt=TYPHOON_PROMPT, scripts=["Thai"]),
    "qari-ocr-0.3": dict(model="NAMAA-Space/Qari-OCR-v0.3-VL-2B-Instruct", name="Qari-OCR v0.3", params="2B",
                         prompt=QARI_PROMPT, scripts=["Arab"]),
    # OCR models with their own prompt: all scripts
    "chandra": dict(model="datalab-to/chandra", name="Chandra", params="9B", prompt=CHANDRA_PROMPT),
    "xiaomi-ocr-0": dict(model="xiaomi-research/Xiaomi-OCR-0", name="Xiaomi-OCR-0", params="0.9B", prompt=XIAOMI_PROMPT,
                         max_tokens=12000),
    # settings of uv-scripts/ocr granite-docling-v2-saturate.py; needs vllm 0.35 and docling-core
    "granite-docling-v2": dict(model="ibm-granite/granite-docling-v2-2b", name="Granite Docling V2", params="2B",
                               prompt="<doclang>", max_tokens=16384, llm_kw=dict(model_impl="transformers"),
                               skip_special=False, post="doclang", max_model_len=32768),
    # hpd-parsing-saturate.py --no-fork: the card's plain prompt (fork mode needs Paddle's vLLM fork)
    "hpd-parsing": dict(model="PaddlePaddle/HPD-Parsing", name="HPD-Parsing", params="1.1B", prompt="document parsing.",
                        max_tokens=8000, trust=True),
    # general VLMs: all scripts, one plain prompt
    "qwen2.5-vl-7b": dict(model="Qwen/Qwen2.5-VL-7B-Instruct", name="Qwen2.5-VL-7B", params="8B"),
    "gemma-3-12b": dict(model="google/gemma-3-12b-it", name="Gemma 3 12B", params="12B"),
    "internvl3.5-8b": dict(model="OpenGVLab/InternVL3_5-8B", name="InternVL3.5-8B", params="8B", trust=True),
    "ovis2.5-9b": dict(model="AIDC-AI/Ovis2.5-9B", name="Ovis2.5-9B", params="9B", trust=True,
                       chat_kwargs={"enable_thinking": False}),
    "kimi-vl-a3b": dict(model="moonshotai/Kimi-VL-A3B-Instruct", name="Kimi-VL-A3B-Instruct", params="16B (3B active)",
                        trust=True),
    "glm-4.1v-9b-thinking": dict(model="zai-org/GLM-4.1V-9B-Thinking", name="GLM-4.1V-9B-Thinking", params="10B",
                                 mm_limit={"image": 1, "video": 0}),
    # newest general multimodal models (2026): thinking off, card settings for images
    "gemma-4-31b": dict(model="google/gemma-4-31B-it", name="Gemma 4 31B", params="31B", tp=2, **GEMMA4),
    "gemma-4-26b-a4b": dict(model="google/gemma-4-26B-A4B-it", name="Gemma 4 26B-A4B", params="26B (4B active)", tp=2,
                            **GEMMA4),
    "gemma-4-12b": dict(model="google/gemma-4-12B-it", name="Gemma 4 12B", params="12B", **GEMMA4),
    "gemma-4-e4b": dict(model="google/gemma-4-E4B-it", name="Gemma 4 E4B", params="8B (4B effective)", **GEMMA4),
    "qwen4-35b-a3b": dict(model="Qwen/Qwen4-35B-A3B", name="Qwen4-35B-A3B", params="35B (3B active)", tp=2, trust=True,
                          chat_kwargs={"enable_thinking": False}),
    "qwen3.6-27b": dict(model="Qwen/Qwen3.6-27B", name="Qwen3.6-27B", params="27B", tp=2,
                        chat_kwargs={"enable_thinking": False}),
    "qwen3.6-35b-a3b": dict(model="Qwen/Qwen3.6-35B-A3B", name="Qwen3.6-35B-A3B", params="35B (3B active)", tp=2,
                            chat_kwargs={"enable_thinking": False}),
    "qwen3.5-9b": dict(model="Qwen/Qwen3.5-9B", name="Qwen3.5-9B", params="9B", chat_kwargs={"enable_thinking": False}),
    "minicpm-v-4.5": dict(model="openbmb/MiniCPM-V-4_5", name="MiniCPM-V 4.5", params="8B", trust=True,
                          chat_kwargs={"enable_thinking": False}),
    "mistral-small-3.2": dict(model="mistralai/Mistral-Small-3.2-24B-Instruct-2506", name="Mistral Small 3.2",
                              params="24B", mistral=True),
}
MAX_TOKENS = 8_192


def parse_doclang(raw):
    """DocLang XML to markdown with docling-core, as granite-docling-v2-saturate.py does; raw text if it fails."""
    from docling_core.transforms.deserializer.doclang import DocLangDocDeserializer
    try:
        return DocLangDocDeserializer().deserialize_str(raw).export_to_markdown()
    except Exception:
        return raw


def strip_gemma4(raw):
    """Drop Gemma 4's (empty) thought channel and its other control tokens."""
    raw = re.sub(r"<\|channel>thought\n.*?<channel\|>", "", raw, flags=re.S)
    return re.sub(r"<\|?[a-z_]+\|?>|<turn\|>|<eos>", "", raw).strip()


def make_message(image_bytes, prompt):
    from PIL import Image
    buf = io.BytesIO()
    Image.open(io.BytesIO(image_bytes)).convert("RGB").save(buf, format="PNG")
    uri = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
    return [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": uri}},
                                         {"type": "text", "text": prompt}]}]


def main():
    import pyarrow as pa
    import pyarrow.parquet as pq
    from huggingface_hub import HfApi
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--preset", required=True, choices=sorted(PRESETS))
    ap.add_argument("--bench", required=True)
    ap.add_argument("--image-column", default="img_plain", choices=["img_plain", "img_old_document"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch-size", type=int, default=2048, help="rows sent to vLLM per call")
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--max-model-len", type=int, default=16384)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.9)
    ap.add_argument("--tensor-parallel-size", type=int, default=0, help="default: the preset's (1 if unset)")
    ap.add_argument("--disable-custom-all-reduce", action="store_true", help="for tensor parallel over PCIe without P2P")
    args = ap.parse_args()
    p = PRESETS[args.preset]
    prompt = p.get("prompt", GENERIC_PROMPT)
    revision = HfApi().model_info(p["model"]).sha  # record the exact weights

    from vllm import LLM, SamplingParams
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    files = sorted(Path(args.bench).glob("*.parquet"))
    if p.get("scripts"):
        files = [f for f in files if f.name.split("_")[0] in p["scripts"]]
    k, n = (int(x) for x in args.shard.split("/"))
    files = files[k::n]
    max_model_len = p.get("max_model_len", args.max_model_len)
    kw = dict(tokenizer_mode="mistral", config_format="mistral", load_format="mistral") if p.get("mistral") else {}
    llm = LLM(model=p["model"], revision=revision, trust_remote_code=p.get("trust", False),
              max_model_len=max_model_len, gpu_memory_utilization=args.gpu_memory_utilization,
              limit_mm_per_prompt=p.get("mm_limit", {"image": 1}), tensor_parallel_size=args.tensor_parallel_size or p.get("tp", 1), **kw,
              disable_custom_all_reduce=args.disable_custom_all_reduce, **p.get("llm_kw", {}))
    max_tokens = p.get("max_tokens", MAX_TOKENS)
    params = SamplingParams(temperature=0.0, max_tokens=max_tokens, skip_special_tokens=p.get("skip_special", True))
    post = {"doclang": parse_doclang, "gemma4": strip_gemma4}.get(p.get("post"), lambda x: x)
    entry = {"model_id": p["model"], "model_name": p["name"], "revision": revision, "column_name": "markdown",
             "timestamp": datetime.now().isoformat(), "task": "ocr", "temperature": 0.0, "max_tokens": max_tokens}
    if p.get("chat_kwargs"):
        entry["chat_template_kwargs"] = p["chat_kwargs"]
    t0, total = time.time(), 0

    def flush(group):
        tables = [pq.read_table(f) for f in group]
        msgs = [make_message(im["bytes"], prompt) for t in tables for im in t.column(args.image_column).to_pylist()]
        texts = [post(o.outputs[0].text.strip()).strip() for o in llm.chat(msgs, params, use_tqdm=False,
                                                                   chat_template_kwargs=p.get("chat_kwargs"))]
        pos = 0
        for f, t in zip(group, tables):
            part = texts[pos:pos + t.num_rows]; pos += t.num_rows
            keep = [c for c in t.column_names if not c.startswith("img_")]
            o = t.select(keep).append_column("markdown", pa.array(part, pa.string())) \
                .append_column("inference_info", pa.array([json.dumps([entry])] * len(part), pa.string()))
            pq.write_table(o, out / f.name)
            print(f"{f.name}: {len(part)} rows, {time.time() - t0:.0f} s", flush=True)
        return len(texts)

    group, rows = [], 0
    for f in files:
        if (out / f.name).exists():
            total += pq.ParquetFile(out / f.name).metadata.num_rows
            continue
        group.append(f); rows += pq.ParquetFile(f).metadata.num_rows
        if rows >= args.batch_size:
            total += flush(group); group, rows = [], 0
    if group:
        total += flush(group)

    meta = {"input_dataset": "cis-lmu/GlotOCR-bench", "dataset_config": out.name, "split": "test",
            "image_column": args.image_column, "output_column": "markdown", "task": "ocr",
            "batch_size": args.batch_size, "max_tokens": max_tokens, "max_model_len": max_model_len,
            "temperature": 0.0, "prompt": prompt, "scripts": p.get("scripts", "all"), "total_samples": total,
            "model": p["model"], "model_revision": revision, "model_parameters": p["params"],
            "processing_time_minutes": round((time.time() - t0) / 60, 1),
            "source_dataset_sha": "6a4b2d6785399357b46af6c989173ba3d9e9be8e",
            "pipeline": "github.com/cisnlp/GlotOCR-bench evaluation/ocr", "script": "vlm_ocr.py",
            "preset": args.preset, "shard": args.shard, "created_at": datetime.now().isoformat()}
    name = "_run_metadata.json" if n == 1 else f"_run_metadata.shard{k}of{n}.json"
    (out / name).write_text(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
