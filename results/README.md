# Results

This folder stores publishable outputs from completed runs. Runtime state, temporary part files, and logs stay under `runs/` and are ignored by Git.

## Full Chart-Dataset Run

```text
full-chart-dataset/
|-- chart_dataset_qwen25vl_3b_fp16_nllb_bangla.csv
`-- chart_dataset_qwen25vl_3b_fp16_nllb_bangla.xlsx
```

Configuration:

- Input dataset: local Chart-Dataset manifest
- Images: 15,049
- English summary model: `Qwen/Qwen2.5-VL-3B-Instruct`
- Translation model: `facebook/nllb-200-distilled-600M`
- Qwen mode: FP16, CUDA, no quantization
- Image budget: `--qwen-max-pixels 401408`
- Summary cap: `--max-new-tokens 250`
- Failed rows: 0

Columns include source metadata, `english_summary`, `bangla_summary`, original Qwen status fields, and translation status fields.

## Sample Runs

```text
qwen2_5_vl_200_chart_summaries.csv
qwen2_5_vl_200_chart_summaries.xlsx
qwen2_5_vl_3b_fp16_200_chart_summaries.csv
qwen2_5_vl_3b_fp16_200_chart_summaries.xlsx
```

These are smaller 200-image development and comparison runs.

## Archive

`archive/` contains older local deliverables that are useful for reference but are not the primary current output.
