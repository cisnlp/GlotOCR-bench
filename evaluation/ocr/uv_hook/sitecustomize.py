"""Run an unchanged uv-scripts/ocr script on local GlotOCR Bench files.

Put this folder on PYTHONPATH and set:
  GLOTOCR_SCRIPT  file name of the uv-script (only that process is patched, not vLLM workers)
  GLOTOCR_BENCH   folder with the benchmark parquet files
  GLOTOCR_OUT     output folder: one parquet file per input file, without the image columns
  GLOTOCR_SHARD   K/N: this process takes files K, K+N, K+2N, ... (sorted by name)
The script's load_dataset returns the benchmark rows; its push_to_hub writes the files instead.
"""
import os
import sys

_S = os.environ.get("GLOTOCR_SCRIPT")
if _S and sys.argv and os.path.basename(sys.argv[0]) == _S:
    import json
    import time
    from datetime import datetime
    from pathlib import Path

    import datasets
    import huggingface_hub
    import pyarrow.parquet as pq

    _t0 = time.time()
    _out = Path(os.environ["GLOTOCR_OUT"]); _out.mkdir(parents=True, exist_ok=True)
    _k, _n = (int(x) for x in os.environ.get("GLOTOCR_SHARD", "0/1").split("/"))
    _all = sorted(Path(os.environ["GLOTOCR_BENCH"]).glob("*.parquet"))
    _files = [f for f in _all[_k::_n] if not (_out / f.name).exists()]  # resume
    if not _files:
        print("glotocr: nothing to do", flush=True); sys.exit(0)
    _sizes = [pq.ParquetFile(f).metadata.num_rows for f in _files]
    print(f"glotocr: {len(_files)} files, {sum(_sizes)} rows", flush=True)

    def _load_dataset(*a, **kw):
        return datasets.Dataset.from_parquet([str(f) for f in _files], keep_in_memory=False)

    def _save(self, *a, **kw):
        assert len(self) == sum(_sizes), (len(self), sum(_sizes))
        drop = [c for c in ("img_plain", "img_old_document", "image") if c in self.column_names]
        self = self.remove_columns(drop)
        pos = 0
        for f, m in zip(_files, _sizes):
            self.select(range(pos, pos + m)).to_parquet(str(_out / f.name)); pos += m
            print(f"glotocr: {f.name}: {m} rows", flush=True)
        meta = {"input_dataset": "cis-lmu/GlotOCR-bench", "split": "test", "script": _S,
                "pipeline": "uv-scripts/ocr", "uv_scripts_commit": os.environ.get("GLOTOCR_UV_COMMIT"),
                "argv": sys.argv[1:], "total_samples": len(self), "shard": f"{_k}/{_n}",
                "processing_time_minutes": round((time.time() - _t0) / 60, 1),
                "source_dataset_sha": "6a4b2d6785399357b46af6c989173ba3d9e9be8e",
                "wrapper": "github.com/cisnlp/GlotOCR-bench evaluation/ocr/uv_hook",
                "created_at": datetime.now().isoformat()}
        (_out / f"_run_metadata.shard{_k}of{_n}.json").write_text(json.dumps(meta, indent=2))

    def _noop(*a, **kw):
        return None

    datasets.load_dataset = _load_dataset
    datasets.Dataset.push_to_hub = _save
    datasets.DatasetDict.push_to_hub = lambda self, *a, **kw: _save(self["train"] if "train" in self else next(iter(self.values())), *a, **kw)
    huggingface_hub.login = _noop
    huggingface_hub.DatasetCard.push_to_hub = _noop
    huggingface_hub.DatasetCard.load = classmethod(lambda cls, *a, **kw: cls("---\n---\n"))
    huggingface_hub.HfApi.create_repo = _noop
    huggingface_hub.create_repo = _noop
