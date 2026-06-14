# Scripts

Operational helpers for local runs.

## Staged Full-Dataset Run

- `build_manifest.py`: create image manifests from local raw datasets.
- `check_progress.py`: inspect the staged SQLite state without loading model code.
- `merge_staged_results.py`: merge staged Qwen part CSVs.
- `run_continuous_train_s.ps1`: resume-safe PowerShell loop for the long `train_s` stage.
- `run_nllb_translation.py`: resume-safe translation-only pass over completed English summaries.

## Benchmarks

- `benchmarks/benchmark_qwen25vl_7b_50.py`: benchmark helper for Qwen2.5-VL 7B experiments.
