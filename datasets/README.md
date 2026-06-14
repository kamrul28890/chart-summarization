# Datasets

This directory separates small publishable inputs from large local-only datasets.

## Tracked Sample

```text
sample/
`-- antu_todo_200_charts.zip
```

The sample ZIP is small enough to keep in GitHub and is the default input for `run_pipeline.py`.

## Local Raw Data

```text
local/
|-- Chart-Dataset.zip
|-- chart-images.zip
`-- chart-images/
```

`datasets/local/` is ignored by Git. It holds raw datasets and extracted full-image folders that are too large for normal repository storage.

Use external storage, a dataset registry, or Git LFS with confirmed quota before publishing those raw files.
