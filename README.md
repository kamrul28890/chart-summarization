# Chart Summarization Pipeline

Local research pipeline for generating English chart summaries with Qwen2.5-VL and Bangla translations with Meta/Facebook NLLB.

## Current Status

The full Chart-Dataset run is complete.

- Images processed: 15,049 / 15,049
- English summary model: `Qwen/Qwen2.5-VL-3B-Instruct`
- Translation model: `facebook/nllb-200-distilled-600M`
- Qwen mode: FP16, CUDA, no quantization
- Image budget: `--qwen-max-pixels 401408`
- Summary length cap: `--max-new-tokens 250`
- Failed rows: 0

Final promoted outputs:

```text
results/full-chart-dataset/
|-- chart_dataset_qwen25vl_3b_fp16_nllb_bangla.csv
`-- chart_dataset_qwen25vl_3b_fp16_nllb_bangla.xlsx
```

The original staged run artifacts remain under `runs/chart_dataset_qwen25vl_3b_fp16_final/`, which is ignored by Git because it contains local state, logs, and intermediate part files.

## Repository Layout

```text
.
|-- README.md
|-- requirements.txt
|-- run_pipeline.py
|-- run_pipeline_fp16.py
|-- run_staged_pipeline.py
|-- run_staged_qwen3b_fp16.py
|-- run_chart_dataset_final_3b_fp16.py
|-- datasets/
|   |-- README.md
|   |-- sample/
|   `-- local/                 # ignored raw local datasets
|-- docs/
|   |-- ai_coding_workflow.md
|   |-- desktop_cuda_runbook.md
|   |-- staged_workflow.md
|   `-- technical_outline.md
|-- notebooks/
|-- results/
|   |-- README.md
|   |-- full-chart-dataset/
|   `-- archive/
|-- scripts/
|   |-- benchmarks/
|   |-- build_manifest.py
|   |-- check_progress.py
|   |-- merge_staged_results.py
|   |-- run_continuous_train_s.ps1
|   `-- run_nllb_translation.py
`-- cluster_qwen25vl_7b_fp16_nllb/
```

Generated folders such as `.venv/`, `data/`, `manifests/`, `outputs/`, `reports/`, and `runs/` are local-only and ignored.

## Setup

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
```

Verify CUDA:

```powershell
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0))"
```

## Common Commands

Run a small sample smoke test:

```powershell
python run_pipeline.py --limit 2 --no-translate --qwen-max-pixels 401408
```

Check full staged-run progress:

```powershell
.\.venv\Scripts\python.exe scripts\check_progress.py --show-next
```

Resume the final staged Qwen run if needed:

```powershell
.\scripts\run_continuous_train_s.ps1
```

Check NLLB translation status:

```powershell
.\.venv\Scripts\python.exe scripts\run_nllb_translation.py --status
```

Merge staged English-only parts:

```powershell
.\.venv\Scripts\python.exe scripts\merge_staged_results.py `
  --run-dir runs\chart_dataset_qwen25vl_3b_fp16_final
```

## Notes

- Raw full datasets are intentionally stored in `datasets/local/` and ignored by Git.
- Publishable results belong in `results/`.
- Reproducibility notes and GPU runbooks live in `docs/`.
- The full translated dataset is available locally at `results/full-chart-dataset/`.
