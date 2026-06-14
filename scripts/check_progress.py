import argparse
import csv
import sqlite3
from pathlib import Path


DEFAULT_RUN_DIR = Path("runs/chart_dataset_qwen25vl_3b_fp16_final")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Show staged Chart-Dataset progress without loading model code."
    )
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=DEFAULT_RUN_DIR,
        help="Run directory containing state.sqlite and parts/.",
    )
    parser.add_argument(
        "--show-next",
        action="store_true",
        help="Print the next pending row after the progress summary.",
    )
    return parser.parse_args()


def count_latest_part_rows(parts_dir: Path) -> tuple[Path | None, int]:
    part_paths = sorted(parts_dir.glob("part_*.csv"))
    if not part_paths:
        return None, 0

    latest = part_paths[-1]
    with latest.open(newline="", encoding="utf-8-sig") as handle:
        row_count = sum(1 for _ in csv.DictReader(handle))
    return latest, row_count


def main():
    args = parse_args()
    db_path = args.run_dir / "state.sqlite"
    if not db_path.is_file():
        raise FileNotFoundError(f"State database not found: {db_path}")

    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row

    rows = conn.execute(
        """
        SELECT split, family, status, COUNT(*) AS count
        FROM images
        GROUP BY split, family, status
        ORDER BY split, family, status
        """
    ).fetchall()

    done = 0
    pending = 0
    failed = 0
    total = 0
    print("State counts:")
    for row in rows:
        count = row["count"]
        total += count
        if row["status"] == "done":
            done += count
        elif row["status"] == "pending":
            pending += count
        elif row["status"] == "failed":
            failed += count
        print(f"  {row['split']}_{row['family']}\t{row['status']}\t{count}")

    percent = (done / total * 100) if total else 0
    print()
    print(
        f"Overall: {done}/{total} done ({percent:.2f}%), "
        f"{pending} pending, {failed} failed"
    )

    latest_part, latest_rows = count_latest_part_rows(args.run_dir / "parts")
    if latest_part:
        print(f"Latest part: {latest_part.name} ({latest_rows} rows)")
    else:
        print("Latest part: none")

    if args.show_next:
        next_row = conn.execute(
            """
            SELECT image_id, image_path
            FROM images
            WHERE status = 'pending'
            ORDER BY
                CASE split
                    WHEN 'valid' THEN 0
                    WHEN 'test' THEN 1
                    WHEN 'train' THEN 2
                    ELSE 3
                END,
                family,
                numeric_id,
                image_name
            LIMIT 1
            """
        ).fetchone()
        if next_row:
            print(f"Next pending: {next_row['image_id']} -> {next_row['image_path']}")
        else:
            print("Next pending: none")


if __name__ == "__main__":
    main()
