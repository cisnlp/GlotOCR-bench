# GlotOCR-bench

<p align="center">
<a href="https://huggingface.co/datasets/cis-lmu/GlotOCR-bench">
  <img alt="HuggingFace Benchmark" src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Benchmark-8A2BE2">
</a>
<a href="https://huggingface.co/datasets/cis-lmu/GlotOCR-bench-v1.0-results">
  <img alt="HuggingFace Results" src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Model Run Results-blue">
</a>
<a href="https://cisnlp.github.io/GlotOCR-bench/">
  <img alt="Leaderboard" src="https://img.shields.io/badge/%F0%9F%8F%86-Leaderboard-yellow">
</a>
<a href="https://arxiv.org/abs/2604.12978">
  <img alt="arXiv" src="https://img.shields.io/badge/arXiv-2604.12978-b31b1b.svg">
</a>
</p>

A multilingual OCR benchmark covering a wide range of writing scripts, designed to evaluate OCR models across hundreds of languages.

---

## Benchmark & Results

The benchmark dataset is available at:
[cis-lmu/GlotOCR-bench](https://huggingface.co/datasets/cis-lmu/GlotOCR-bench)

Per-model evaluation results are available at:
[cis-lmu/GlotOCR-bench-v1.0-results](https://huggingface.co/datasets/cis-lmu/GlotOCR-bench-v1.0-results)

The leaderboard at [cisnlp.github.io/GlotOCR-bench](https://cisnlp.github.io/GlotOCR-bench/) reads its numbers from [`results/`](results/): [`results/index.json`](results/index.json) describes the benchmark (metrics, tiers, variants) and lists one JSON file per model and variant (`results/plain/<model>.json`, `results/old/<model>.json`, the degraded rendering), each with the overall and tier scores and, for every script, its Acc@5, CER and number of samples.

---

## Dataset

All dataset-related code is in the `dataset/` folder.

### 1. Fonts

Download and organize Google Fonts by script by running:

```bash
python dataset/fonts/get_fonts.py
```

Alternatively, you can download the version we used directly from Hugging Face:
[cis-lmu/google_fonts](https://huggingface.co/datasets/cis-lmu/google_fonts)

### 2. Seed Text

Place per-script sentence CSVs in `dataset/seed/seed_data/`. You can generate them from a clone of the GlotLID corpus by running:

```bash
python dataset/seed/get_seed.py --corpus path/to/glotlid-corpus --out dataset/seed/seed_data
```

- It reads the trained text of the corpus (its `data/` folder).
- It skips the `zxx_*` labels (no language), synthetic and random text, and machine-made variants of other files (`-nfd`, `-plain`, ...).
- Bibles and lyrics are read last, and `_jw` lines are used only if a script has too few other lines.

The GlotLID corpus is available at:
[cis-lmu/glotlid-corpus](https://huggingface.co/datasets/cis-lmu/glotlid-corpus)

### 3. Image Generation

We provide two rendering profiles (`PLAIN` and `OLD_DOCUMENT`). You can adjust parameters in `dataset/ocr_generator/config.py` and the rendering logic in `dataset/ocr_generator/engine.py`, then generate images by running:

```bash
python dataset/ocr_generator/main.py
```

To export the generated images to Parquet format:

```bash
python dataset/ocr_generator/export.py
```

---

## Evaluation

### 1. Run OCR Models

Run the OCR models on the dataset using the scripts provided at:
[uv-scripts/ocr](https://huggingface.co/datasets/uv-scripts/ocr)

Models that are not there, or that we run differently, have a script in `evaluation/ocr/`:
- `tesseract.py`: Tesseract 5 with the tessdata_best script models. Tesseract is told the script of each image. Scripts without a model use the Latin model.
- `churro.py`: CHURRO (stanford-oval/churro-3B) on vLLM, with its own prompt. Its XML output is turned into text with CHURRO's own extractor.
- `qianfan.py`: Qianfan-OCR (baidu/Qianfan-OCR) on vLLM, with the prompt "Parse this document to Markdown."
- `surya_ocr2.py`: Surya OCR 2 through the uv-scripts/ocr script, reading the local benchmark files.
- `unlimited_ocr2.py`: Unlimited-OCR-2 (baidu/Unlimited-OCR-2) on its SGLang build, one page per request.

`evaluation/metrics/export_results.py` writes the leaderboard files in `results/` from the metrics of one run.

### 2. Compute Metrics

The outputs of the evaluated models are in [cis-lmu/GlotOCR-bench-v1.0-results](https://huggingface.co/datasets/cis-lmu/GlotOCR-bench-v1.0-results), one folder per model and image variant. `evaluation/metrics/configs.py` reads them from a local copy:

```bash
hf download cis-lmu/GlotOCR-bench-v1.0-results --repo-type dataset --local-dir GlotOCR-bench-v1.0-results
```

Set `DATASET_ROOT` in `configs.py` to that folder, then compute CER, Acc@k, and ScriptAcc metrics by running:

```bash
cd evaluation/metrics
python main.py
```

Results are saved per model under `evaluation/res_v1.0/`, including per-script, per-language, and tier-level (high / mid / low resource) breakdowns.

### 3. Metrics

- CER is the Levenshtein distance divided by the length of the ground truth, with all whitespace removed and capped at 1.
- To allow for small expected variations in the output, each sample gets the lowest CER of six comparisons: as written, against the reversed ground truth, both lowercased, lowercased and reversed, with nonspacing marks (Unicode category Mn) removed from the output, and lowercased with those marks removed.
- Reported scores are therefore upper bounds of a strict CER.
- Acc@k is the share of samples with CER of at most k%.
- ScriptAcc is the share of outputs whose main script (by [GlotScript](https://github.com/cisnlp/GlotScript)) is the expected script.
- Tiers: high = Latn; mid = Arab, Cyrl, Deva, Hani, Jpan, Hang, Grek, Hebr, Thai; low = all other scripts. A tier score is the mean over its scripts, and Overall is the mean of the three tiers.

---

## License

- Code in this repository: MIT ([LICENSE](LICENSE)).
- Benchmark data ([cis-lmu/GlotOCR-bench](https://huggingface.co/datasets/cis-lmu/GlotOCR-bench)): GlotOCR Open Evaluation License v1.0, for evaluation only. Its metadata is CC0-1.0, and each text keeps the license of its source (see the dataset card).
- Fonts ([cis-lmu/google_fonts](https://huggingface.co/datasets/cis-lmu/google_fonts)): SIL Open Font License 1.1.

---

## Citation

```bibtex
@misc{kargaran2026glotocrbench,
      title={GlotOCR Bench: OCR Models Still Struggle Beyond a Handful of Unicode Scripts}, 
      author={Amir Hossein Kargaran and Nafiseh Nikeghbal and Jana Diesner and François Yvon and Hinrich Schütze},
      year={2026},
      eprint={2604.12978},
      archivePrefix={arXiv},
      primaryClass={cs.CL},
      url={https://arxiv.org/abs/2604.12978}, 
}
```
