import argparse
import gc
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from time import perf_counter

import pandas as pd
import torch
from PIL import Image
from tqdm.auto import tqdm
from transformers import AutoProcessor, BitsAndBytesConfig, Qwen2_5_VLForConditionalGeneration

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from run_pipeline import (
    SINGLE_PASS_PROMPT,
    VL_MODEL_NAME,
    find_images,
    format_cuda_memory,
    resolve_input,
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Benchmark Qwen2.5-VL 7B 8-bit and FP16 on the same 50 chart images."
    )
    parser.add_argument(
        "--input",
        default="datasets/sample/antu_todo_200_charts.zip",
        help="Folder or ZIP containing the 200-image sample set.",
    )
    parser.add_argument("--limit", type=int, default=50, help="Number of images to run.")
    parser.add_argument(
        "--skip",
        type=int,
        default=0,
        help="Skip this many images after applying --limit. Useful for completing an interrupted run.",
    )
    parser.add_argument(
        "--output-root",
        default="outputs/qwen25vl_7b_50_benchmark",
        help="Root folder where a timestamped benchmark folder will be created.",
    )
    parser.add_argument(
        "--modes",
        nargs="+",
        choices=["bnb8", "fp16"],
        default=["bnb8", "fp16"],
        help="Benchmark modes to run, in order.",
    )
    parser.add_argument("--vl-model-name", default=VL_MODEL_NAME)
    parser.add_argument("--qwen-min-pixels", type=int, default=128 * 28 * 28)
    parser.add_argument("--qwen-max-pixels", type=int, default=768 * 28 * 28)
    parser.add_argument("--max-new-tokens", type=int, default=250)
    parser.add_argument(
        "--fp16-device-map",
        choices=["auto", "cuda"],
        default="auto",
        help="Use auto by default because 7B FP16 usually cannot fit fully on an 8 GB GPU.",
    )
    parser.add_argument("--fp16-max-gpu-memory", default="7GiB")
    parser.add_argument("--timing-window", type=int, default=10)
    parser.add_argument(
        "--no-progress",
        action="store_true",
        help="Disable tqdm progress output for long redirected Windows runs.",
    )
    return parser.parse_args()


def run_command(command: list[str]) -> dict:
    try:
        result = subprocess.run(command, capture_output=True, text=True, check=False)
    except FileNotFoundError as exc:
        return {"ok": False, "error": str(exc), "stdout": "", "stderr": ""}
    return {
        "ok": result.returncode == 0,
        "returncode": result.returncode,
        "stdout": result.stdout,
        "stderr": result.stderr,
    }


def snapshot_gpu(label: str, output_dir: Path) -> dict:
    output = run_command(["nvidia-smi"])
    text = output.get("stdout") or output.get("stderr") or json.dumps(output, indent=2)
    path = output_dir / f"nvidia_smi_{label}.txt"
    path.write_text(text, encoding="utf-8")
    return {"label": label, "cuda_memory": format_cuda_memory(), "nvidia_smi_file": str(path)}


def free_torch_memory():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()
        torch.cuda.synchronize()


def build_output_dir(root: Path) -> Path:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = root / stamp
    output_dir.mkdir(parents=True, exist_ok=False)
    return output_dir


def load_model(args, mode: str):
    processor = AutoProcessor.from_pretrained(
        args.vl_model_name,
        min_pixels=args.qwen_min_pixels,
        max_pixels=args.qwen_max_pixels,
    )

    kwargs = {
        "torch_dtype": torch.float16,
        "attn_implementation": "sdpa",
    }
    if mode == "bnb8":
        kwargs["device_map"] = {"": 0}
        kwargs["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
    elif args.fp16_device_map == "cuda":
        kwargs["device_map"] = {"": 0}
    else:
        kwargs["device_map"] = "auto"
        kwargs["max_memory"] = {0: args.fp16_max_gpu_memory, "cpu": "48GiB"}
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(args.vl_model_name, **kwargs)
    model.eval()
    return processor, model


def generate_summary(processor, model, image: Image.Image, max_new_tokens: int) -> str:
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": SINGLE_PASS_PROMPT},
            ],
        }
    ]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[text], images=[image], return_tensors="pt")
    inputs = {key: value.to("cuda") for key, value in inputs.items()}
    input_len = inputs["input_ids"].shape[1]

    with torch.inference_mode():
        output = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            use_cache=True,
            temperature=None,
            top_p=None,
        )
    new_tokens = output[0][input_len:]
    return processor.decode(new_tokens, skip_special_tokens=True).strip()


def run_mode(args, mode: str, image_paths: list[Path], output_dir: Path) -> dict:
    mode_dir = output_dir / mode
    mode_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "mode": mode,
        "status": "started",
        "image_count_requested": len(image_paths),
        "started_at": datetime.now().isoformat(timespec="seconds"),
    }
    summary["gpu_before_cleanup"] = snapshot_gpu(f"{mode}_before_cleanup", output_dir)
    free_torch_memory()
    summary["gpu_after_cleanup"] = snapshot_gpu(f"{mode}_after_cleanup", output_dir)

    processor = model = None
    rows = []
    durations = []
    partial_csv = mode_dir / f"{mode}_partial.csv"
    started = perf_counter()
    try:
        load_started = perf_counter()
        processor, model = load_model(args, mode)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        summary["load_seconds"] = perf_counter() - load_started
        summary["gpu_after_load"] = snapshot_gpu(f"{mode}_after_load", output_dir)

        progress = image_paths if args.no_progress else tqdm(image_paths, desc=f"{mode} summaries", unit="img")
        for index, image_path in enumerate(progress, start=1):
            item_started = perf_counter()
            if not args.no_progress:
                progress.set_postfix_str(image_path.name[:32])
            with Image.open(image_path) as img:
                english_summary = generate_summary(
                    processor,
                    model,
                    img.convert("RGB"),
                    max_new_tokens=args.max_new_tokens,
                )
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            elapsed = perf_counter() - item_started
            durations.append(elapsed)
            rows.append(
                {
                    "mode": mode,
                    "image_index": index,
                    "image_name": image_path.name,
                    "image_path": str(image_path),
                    "seconds": elapsed,
                    "english_summary": english_summary,
                }
            )
            pd.DataFrame(rows).to_csv(partial_csv, index=False, encoding="utf-8-sig")

            recent = durations[-max(1, args.timing_window) :]
            avg_recent = sum(recent) / len(recent)
            avg_total = sum(durations) / len(durations)
            eta_minutes = (avg_recent * (len(image_paths) - index)) / 60
            if not args.no_progress:
                progress.set_postfix(
                    {
                        "last_s": f"{elapsed:.1f}",
                        "avg_s": f"{avg_total:.1f}",
                        "eta_min": f"{eta_minutes:.1f}",
                    }
                )

        result_df = pd.DataFrame(rows)
        result_df.to_csv(mode_dir / f"{mode}_results.csv", index=False, encoding="utf-8-sig")
        result_df.to_excel(mode_dir / f"{mode}_results.xlsx", index=False)
        summary["status"] = "completed"
    except Exception as exc:
        summary["status"] = "failed"
        summary["error_type"] = type(exc).__name__
        summary["error"] = str(exc)
        if rows:
            pd.DataFrame(rows).to_csv(partial_csv, index=False, encoding="utf-8-sig")
    finally:
        total_seconds = perf_counter() - started
        summary["processed_images"] = len(rows)
        summary["total_seconds"] = total_seconds
        summary["avg_inference_seconds"] = sum(durations) / len(durations) if durations else None
        summary["per_image_min_seconds"] = min(durations) if durations else None
        summary["per_image_max_seconds"] = max(durations) if durations else None
        summary["partial_csv"] = str(partial_csv)
        del model
        del processor
        free_torch_memory()
        summary["gpu_after_unload"] = snapshot_gpu(f"{mode}_after_unload", output_dir)
        summary_path = mode_dir / f"{mode}_summary.json"
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        summary["summary_json"] = str(summary_path)
    return summary


def main():
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this benchmark.")

    output_dir = build_output_dir(Path(args.output_root))
    input_root = resolve_input(args.input)
    image_paths = find_images(input_root, args.limit)
    if args.skip:
        image_paths = image_paths[args.skip :]
    expected = max(args.limit - args.skip, 0)
    if len(image_paths) < expected:
        raise RuntimeError(f"Only found {len(image_paths)} images after --skip, expected {expected}.")

    pd.DataFrame(
        [{"image_index": i, "image_name": p.name, "image_path": str(p)} for i, p in enumerate(image_paths, 1)]
    ).to_csv(output_dir / "selected_images.csv", index=False, encoding="utf-8-sig")

    config = vars(args).copy()
    config["input_root"] = str(input_root)
    config["selected_images_csv"] = str(output_dir / "selected_images.csv")
    config["cuda_device"] = torch.cuda.get_device_name(0)
    (output_dir / "benchmark_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    print(f"Benchmark output: {output_dir}")
    print(f"CUDA device: {config['cuda_device']}")
    print(f"Selected {len(image_paths)} images from {input_root}")

    all_summaries = []
    for mode in args.modes:
        summary = run_mode(args, mode, image_paths, output_dir)
        all_summaries.append(summary)
        print(
            f"{mode}: {summary['status']}, processed {summary['processed_images']}/{len(image_paths)}, "
            f"avg={summary['avg_inference_seconds']} seconds/image"
        )

    (output_dir / "benchmark_summary.json").write_text(
        json.dumps(all_summaries, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
