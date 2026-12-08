#!/usr/bin/env python3
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import orjson as json
from tqdm import tqdm
import xlsxwriter

COLUMN_ORDER = [
    "row_data",
    "row_data_filled",
    "toponyms",
    "col_names",
    "col_names_categorized",
    "year_prediction",
    "duplicate",
    "duplicate_of",
    "has_information",
    "parish_id",
    "book",
    "doctype",
    "book_source",
    "book_year_start",
    "book_year_end",
    "print_type",
    "image_range_start",
    "image_range_end",
    "page_n",
    "in/out",
    "side",
    "file_row",
    "file_path",
    "col_labels"
]

BOOL_COLUMNS = {"duplicate", "has_information"}

WORKBOOK_OPTIONS = {
    "constant_memory": True,
    "strings_to_formulas": False,
    "strings_to_urls": False,
}


def get_ordered_columns(first_record: dict) -> list[str]:
    ordered = [col for col in COLUMN_ORDER if col in first_record]
    seen = set(ordered)
    for col in first_record:
        if col not in seen:
            ordered.append(col)
    return ordered


def write_cell(
    ws: xlsxwriter.worksheet.Worksheet,
    row_idx: int,
    col_idx: int,
    col_name: str,
    val: object,
) -> None:
    if val is None:
        return
    if col_name in BOOL_COLUMNS or isinstance(val, bool):
        ws.write_boolean(row_idx, col_idx, bool(val))
    elif isinstance(val, (int, float)):
        ws.write_number(row_idx, col_idx, val)
    elif isinstance(val, (list, dict)):
        ws.write_string(row_idx, col_idx, json.dumps(val).decode("utf-8"))
    else:
        ws.write_string(row_idx, col_idx, str(val))


def convert_jsonl_to_excel(
    jsonl_path: Path, workbook_options: dict, output_dir: Path
) -> int:
    output_path = output_dir / f"{jsonl_path.stem}.xlsx"
    tmp_path = output_dir / f"{jsonl_path.stem}.tmp.xlsx"

    workbook = xlsxwriter.Workbook(str(tmp_path), workbook_options)
    ws = workbook.add_worksheet("migrations")

    columns: list[str] | None = None
    row_count = 0

    try:
        with open(jsonl_path, "rb") as fp:
            for raw_line in fp:
                if not raw_line.strip():
                    continue
                record = json.loads(raw_line)
                if columns is None:
                    columns = get_ordered_columns(record)
                    ws.write_row(0, 0, columns)

                row_count += 1
                for col_idx, col_name in enumerate(columns):
                    write_cell(
                        ws, row_count, col_idx, col_name, record.get(col_name)
                    )
    finally:
        workbook.close()

    tmp_path.replace(output_path)
    return row_count


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Convert parish migration JSONL files to one Excel (.xlsx) file "
            "per parish."
        )
    )
    parser.add_argument(
        "-i",
        "--input-dir",
        type=Path,
        help="Directory with parish JSONL files."
    )
    parser.add_argument(
        "-o",
        "--output-dir",
        type=Path,
        default=Path("outputs/excel/parishes"),
        help=(
            "Output directory for Excel files "
            "(default: outputs/excel/parishes)"
        )
    )
    parser.add_argument(
        "-w",
        "--workers",
        type=int,
        default=None,
        help="Number of worker processes (default: auto)",
    )
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    jsonl_files = sorted(
        args.input_dir.glob("*.jsonl"),
        key=lambda x: x.stat().st_size,
        reverse=True,
    )
    if not jsonl_files:
        print(f"No .jsonl files found in {args.input_dir}")
        return

    total_rows = 0
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        futures = [
            executor.submit(
                convert_jsonl_to_excel, path, WORKBOOK_OPTIONS, args.output_dir
            )
            for path in jsonl_files
        ]
        for future in tqdm(
            as_completed(futures),
            total=len(futures),
            desc="Converting to Excel",
        ):
            total_rows += future.result()

    print(
        f"Converted {len(jsonl_files)} files ({total_rows:,} rows) -> {args.output_dir}"
    )


if __name__ == "__main__":
    main()
