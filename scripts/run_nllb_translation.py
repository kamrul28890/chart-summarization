import argparse
import csv
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import pandas as pd
import torch
from tqdm.auto import tqdm
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer


DEFAULT_INPUT_DIR = Path("runs/chart_dataset_qwen25vl_3b_fp16_final/parts")
DEFAULT_OUTPUT_DIR = Path("runs/chart_dataset_qwen25vl_3b_fp16_final/nllb_translation")
DEFAULT_MODEL = "facebook/nllb-200-distilled-600M"
BASE_FIELDS = [
    "image_id",
    "image_name",
    "image_path",
    "split",
    "family",
    "numeric_id",
    "english_summary",
    "bangla_summary",
    "status",
    "error",
    "seconds",
    "completed_at",
]
OUTPUT_FIELDS = BASE_FIELDS + [
    "translation_model",
    "translation_seconds",
    "translated_at",
    "translation_status",
    "translation_error",
]


def parse_args():
    parser = argparse.ArgumentParser(
        description="Resume-safe NLLB English-to-Bangla translation for completed staged parts."
    )
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--model-name", default=DEFAULT_MODEL)
    parser.add_argument(
        "--device",
        choices=["auto", "cpu", "cuda"],
        default="auto",
        help="auto uses CUDA when available, otherwise CPU.",
    )
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--limit", type=int, default=0, help="Translate at most N pending rows.")
    parser.add_argument("--retry-failed", action="store_true")
    parser.add_argument("--status", action="store_true")
    parser.add_argument("--no-progress", action="store_true")
    parser.add_argument(
        "--write-merged",
        action="store_true",
        help="Write combined translated CSV/XLSX after all pending rows are complete.",
    )
    return parser.parse_args()


def now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def connect(db_path: Path) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    return conn


def ensure_schema(conn: sqlite3.Connection):
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS translations (
            image_id TEXT PRIMARY KEY,
            part_name TEXT NOT NULL,
            row_index INTEGER NOT NULL,
            image_name TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'pending',
            attempts INTEGER NOT NULL DEFAULT 0,
            last_error TEXT,
            updated_at TEXT
        );
        """
    )
    conn.commit()


def part_paths(input_dir: Path) -> list[Path]:
    paths = sorted(input_dir.glob("part_*.csv"))
    if not paths:
        raise FileNotFoundError(f"No part_*.csv files found in {input_dir}")
    return paths


def import_parts_if_needed(conn: sqlite3.Connection, input_dir: Path):
    existing = conn.execute("SELECT COUNT(*) FROM translations").fetchone()[0]
    if existing:
        return

    rows = []
    for part_path in part_paths(input_dir):
        with part_path.open(newline="", encoding="utf-8-sig") as handle:
            for row_index, row in enumerate(csv.DictReader(handle)):
                if row.get("status") != "done":
                    continue
                if not (row.get("english_summary") or "").strip():
                    continue
                rows.append(
                    (
                        row["image_id"],
                        part_path.name,
                        row_index,
                        row["image_name"],
                        now_iso(),
                    )
                )

    conn.executemany(
        """
        INSERT OR IGNORE INTO translations (
            image_id, part_name, row_index, image_name, updated_at
        )
        VALUES (?, ?, ?, ?, ?)
        """,
        rows,
    )
    conn.commit()
    print(f"Imported {len(rows)} completed English rows into translation state.")


def sync_done_from_outputs(conn: sqlite3.Connection, output_dir: Path):
    parts_dir = output_dir / "parts"
    if not parts_dir.is_dir():
        return

    done_ids = []
    for output_path in sorted(parts_dir.glob("part_*.csv")):
        with output_path.open(newline="", encoding="utf-8-sig") as handle:
            for row in csv.DictReader(handle):
                if (row.get("bangla_summary") or "").strip():
                    done_ids.append((now_iso(), row["image_id"]))

    if done_ids:
        conn.executemany(
            """
            UPDATE translations
            SET status = 'done', last_error = '', updated_at = ?
            WHERE image_id = ?
            """,
            done_ids,
        )
        conn.commit()


def requeue_running(conn: sqlite3.Connection):
    conn.execute(
        """
        UPDATE translations
        SET status = 'pending', last_error = 'Requeued after interrupted run', updated_at = ?
        WHERE status = 'running'
        """,
        (now_iso(),),
    )
    conn.commit()


def print_status(conn: sqlite3.Connection):
    rows = conn.execute(
        """
        SELECT status, COUNT(*) AS count
        FROM translations
        GROUP BY status
        ORDER BY status
        """
    ).fetchall()
    total = sum(row["count"] for row in rows)
    done = sum(row["count"] for row in rows if row["status"] == "done")
    for row in rows:
        print(f"{row['status']}\t{row['count']}")
    percent = (done / total * 100) if total else 0
    print(f"Overall translation: {done}/{total} done ({percent:.2f}%)")


def select_pending(conn: sqlite3.Connection, limit: int, retry_failed: bool) -> list[sqlite3.Row]:
    statuses = ["pending"]
    if retry_failed:
        statuses.append("failed")
    params: list[object] = statuses[:]
    query_limit = ""
    if limit > 0:
        query_limit = "LIMIT ?"
        params.append(limit)

    return conn.execute(
        f"""
        SELECT *
        FROM translations
        WHERE status IN ({','.join('?' for _ in statuses)})
        ORDER BY part_name, row_index
        {query_limit}
        """,
        params,
    ).fetchall()


def mark_running(conn: sqlite3.Connection, image_ids: list[str]):
    conn.executemany(
        """
        UPDATE translations
        SET status = 'running', attempts = attempts + 1, last_error = '', updated_at = ?
        WHERE image_id = ?
        """,
        [(now_iso(), image_id) for image_id in image_ids],
    )
    conn.commit()


def mark_final(conn: sqlite3.Connection, image_id: str, status: str, error: str = ""):
    conn.execute(
        """
        UPDATE translations
        SET status = ?, last_error = ?, updated_at = ?
        WHERE image_id = ?
        """,
        (status, error, now_iso(), image_id),
    )
    conn.commit()


def load_source_rows(input_dir: Path, selected: list[sqlite3.Row]) -> list[dict]:
    selected_by_part: dict[str, set[str]] = {}
    for row in selected:
        selected_by_part.setdefault(row["part_name"], set()).add(row["image_id"])

    rows = []
    for part_name, image_ids in selected_by_part.items():
        source_path = input_dir / part_name
        with source_path.open(newline="", encoding="utf-8-sig") as handle:
            for row in csv.DictReader(handle):
                if row["image_id"] in image_ids:
                    rows.append(row)
    order = {row["image_id"]: index for index, row in enumerate(selected)}
    return sorted(rows, key=lambda row: order[row["image_id"]])


def append_output(output_dir: Path, row: dict):
    parts_dir = output_dir / "parts"
    parts_dir.mkdir(parents=True, exist_ok=True)
    output_path = parts_dir / row["_part_name"]
    file_exists = output_path.exists()

    output_row = {field: row.get(field, "") for field in OUTPUT_FIELDS}
    with output_path.open("a", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=OUTPUT_FIELDS)
        if not file_exists:
            writer.writeheader()
        writer.writerow(output_row)


def translate_batch(tokenizer, model, texts: list[str], device: str, max_new_tokens: int) -> list[str]:
    inputs = tokenizer(
        texts,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=512,
    )
    inputs = {key: value.to(device) for key, value in inputs.items()}
    with torch.inference_mode():
        outputs = model.generate(
            **inputs,
            forced_bos_token_id=tokenizer.convert_tokens_to_ids("ben_Beng"),
            max_new_tokens=max_new_tokens,
        )
    return tokenizer.batch_decode(outputs, skip_special_tokens=True)


def resolve_device(requested: str) -> str:
    if requested == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but torch.cuda.is_available() is false.")
    return requested


def load_model(model_name: str, device: str):
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    kwargs = {}
    if device == "cuda":
        kwargs["torch_dtype"] = torch.float16
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name, **kwargs)
    model.to(device)
    model.eval()
    return tokenizer, model


def write_merged(output_dir: Path):
    parts_dir = output_dir / "parts"
    paths = sorted(parts_dir.glob("part_*.csv"))
    if not paths:
        return
    frames = [pd.read_csv(path) for path in paths]
    merged = pd.concat(frames, ignore_index=True)
    csv_path = output_dir / "chart_dataset_qwen25vl_3b_fp16_nllb_bangla.csv"
    xlsx_path = output_dir / "chart_dataset_qwen25vl_3b_fp16_nllb_bangla.xlsx"
    merged.to_csv(csv_path, index=False, encoding="utf-8-sig")
    merged.to_excel(xlsx_path, index=False)
    print(f"Wrote merged CSV: {csv_path}")
    print(f"Wrote merged XLSX: {xlsx_path}")


def main():
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    conn = connect(args.output_dir / "translation_state.sqlite")
    ensure_schema(conn)
    import_parts_if_needed(conn, args.input_dir)
    sync_done_from_outputs(conn, args.output_dir)
    requeue_running(conn)

    if args.status:
        print_status(conn)
        return

    selected = select_pending(conn, args.limit, args.retry_failed)
    if not selected:
        print("No pending translations.")
        print_status(conn)
        if args.write_merged:
            write_merged(args.output_dir)
        return

    print(f"Selected {len(selected)} rows for translation.")
    print(f"First: {selected[0]['image_name']}")
    print(f"Last:  {selected[-1]['image_name']}")
    device = resolve_device(args.device)
    print(f"Loading {args.model_name} on {device}.")
    tokenizer, model = load_model(args.model_name, device)

    source_rows = load_source_rows(args.input_dir, selected)
    source_part_by_id = {row["image_id"]: row["part_name"] for row in selected}
    progress = source_rows if args.no_progress else tqdm(source_rows, unit="row")
    processed = 0
    failed = 0
    started = perf_counter()

    for start in range(0, len(source_rows), args.batch_size):
        batch = source_rows[start : start + args.batch_size]
        image_ids = [row["image_id"] for row in batch]
        mark_running(conn, image_ids)
        batch_started = perf_counter()
        try:
            translations = translate_batch(
                tokenizer,
                model,
                [row["english_summary"] for row in batch],
                device,
                args.max_new_tokens,
            )
            elapsed_each = (perf_counter() - batch_started) / max(len(batch), 1)
            for row, bangla_summary in zip(batch, translations):
                row = row.copy()
                row["_part_name"] = source_part_by_id[row["image_id"]]
                row["bangla_summary"] = bangla_summary.strip()
                row["translation_model"] = args.model_name
                row["translation_seconds"] = f"{elapsed_each:.2f}"
                row["translated_at"] = now_iso()
                row["translation_status"] = "done"
                row["translation_error"] = ""
                append_output(args.output_dir, row)
                mark_final(conn, row["image_id"], "done")
                processed += 1
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
            for row in batch:
                row = row.copy()
                row["_part_name"] = source_part_by_id[row["image_id"]]
                row["translation_model"] = args.model_name
                row["translation_seconds"] = ""
                row["translated_at"] = now_iso()
                row["translation_status"] = "failed"
                row["translation_error"] = error
                append_output(args.output_dir, row)
                mark_final(conn, row["image_id"], "failed", error)
                failed += 1
        if not args.no_progress:
            progress.update(len(batch))

    if not args.no_progress:
        progress.close()

    total_seconds = perf_counter() - started
    print(
        "Translation summary: "
        f"processed={processed}, failed={failed}, "
        f"total_minutes={total_seconds / 60:.1f}, "
        f"rows_per_hour={(processed / total_seconds * 3600) if total_seconds else 0:.1f}"
    )
    print_status(conn)

    remaining = conn.execute(
        "SELECT COUNT(*) FROM translations WHERE status != 'done'"
    ).fetchone()[0]
    if args.write_merged and remaining == 0:
        write_merged(args.output_dir)


if __name__ == "__main__":
    main()
