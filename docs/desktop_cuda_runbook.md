# Desktop CUDA Runbook

This project was converted from the original Colab notebook into `run_pipeline.py`. The notebook now lives under `notebooks/`, while the command-line runner is the main repeatable workflow.

## Machine Settings Detected

- GPU: NVIDIA GeForce RTX 3070, 8 GB VRAM
- CPU: Intel Core i7-13700KF
- RAM: about 51 GB
- NVIDIA driver: 591.86
- Driver-reported CUDA support: 13.1
- Current global Python: 3.10.11
- Current global PyTorch: CPU-only, so it cannot run CUDA

The notebook did not use quantization. It loaded Qwen with:

```python
torch_dtype=torch.float16,
device_map="auto"
```

For this desktop, the default runner uses 4-bit NF4 bitsandbytes quantization because plain FP16 Qwen2.5-VL-7B is too large for an 8 GB display GPU.

## Setup

Use a clean virtual environment instead of the global Python install:

```powershell
cd "D:\My Projects\chart-summarization-sust"
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
```

Then verify CUDA:

```powershell
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0))"
```

Expected result: `torch.cuda.is_available()` should print `True`.

## Timing Estimate

The runner shows a progress bar with recent speed, full-run average speed, and ETA. For a quick estimate before running everything:

```powershell
python run_pipeline.py --limit 10 --no-translate --qwen-max-pixels 401408
```

Use the printed seconds/image to estimate a larger dataset. For example, 20 seconds/image means about 5.6 hours for 1000 images.

## Smoke Test

Close Ollama and other GPU-heavy apps first if possible. Then run 2 images:

```powershell
python run_pipeline.py --limit 2 --no-translate --qwen-max-pixels 401408
```

The default run uses 4-bit quantization and forces Qwen onto GPU 0. If it fails with CUDA out-of-memory, close more GPU apps and retry. If needed, lower the image token budget:

```powershell
python run_pipeline.py --limit 2 --no-translate --qwen-max-pixels 401408
```

## FP16 Test

The notebook used unquantized FP16. To test that path directly on GPU 0:

```powershell
python run_pipeline_fp16.py
```

This defaults to one image, no quantization, and `--device-map cuda`. On an RTX 3070 8 GB, this may fail with CUDA out-of-memory. That is useful information: it means FP16 does not fit as a pure GPU run on this card.

To allow CPU offload while still using FP16 weights:

```powershell
python run_pipeline.py --quantization none --device-map auto --limit 1 --max-gpu-memory 5GiB
```

Scratch outputs are written to:

```text
outputs\partial_summaries.csv
outputs\testset_summaries_1.xlsx
```

Final outputs that should be kept in the repository should be promoted to `results/` with descriptive names.

## Included Sample ZIP

The included sample ZIP is `datasets/sample/antu_todo_200_charts.zip` and contains 200 images. It is the default input for `run_pipeline.py`. After the smoke test works:

```powershell
python run_pipeline.py --qwen-max-pixels 401408
```

If VRAM is mostly free after closing apps, try:

```powershell
python run_pipeline.py --qwen-max-pixels 802816
```

If the run hits CUDA out-of-memory, lower it:

```powershell
python run_pipeline.py --qwen-max-pixels 401408
```

## Full Local Dataset

The full dataset is expected locally as `datasets/local/chart-images/`. It is not committed because it is about 5.3 GB and contains more than 84,000 files.

```powershell
python run_pipeline.py --input "datasets/local/chart-images" --qwen-max-pixels 401408
```
