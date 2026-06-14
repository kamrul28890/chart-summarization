import sys

from run_staged_pipeline import main


DEFAULT_ARGS = {
    "--manifest": "manifests/chart_dataset_manifest.csv",
    "--run-id": "chart_dataset_qwen25vl_3b_fp16_final",
    "--vl-model-name": "Qwen/Qwen2.5-VL-3B-Instruct",
    "--quantization": "none",
    "--device-map": "cuda",
    "--qwen-max-pixels": "401408",
    "--max-new-tokens": "250",
    "--no-translate": None,
}


def add_default_arg(flag: str, value: str | None = None):
    if flag in sys.argv:
        return
    sys.argv.append(flag)
    if value is not None:
        sys.argv.append(value)


if __name__ == "__main__":
    for flag, value in DEFAULT_ARGS.items():
        add_default_arg(flag, value)
    main()
