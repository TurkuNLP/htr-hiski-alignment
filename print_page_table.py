#!/usr/bin/env python3
import argparse
from pathlib import Path
from src.get_book_page import (
    DEFAULT_METADATA_CSV,
    build_markdown_table,
    find_parish_jsonl,
    load_page_events,
    load_parish_to_id,
)


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Print a single migration book page from parish JSONLs as "
            "a markdown table."
        )
    )
    parser.add_argument(
        "input_dir", type=Path, help="Directory containing parish JSONL files"
    )
    parser.add_argument(
        "book",
        type=str,
        help="Book name, e.g. ahlainen_muuttaneet_1805-1836_ap",
    )
    parser.add_argument("page_n", type=int, help="Page number")
    parser.add_argument(
        "side", type=str, help="Page side, e.g. left, right, both"
    )
    parser.add_argument(
        "direction", type=str, help="Migration direction, e.g. in, out"
    )
    parser.add_argument(
        "-t",
        "--truncate",
        type=int,
        default=None,
        help="Truncate cell values to at most this many characters",
    )
    parser.add_argument(
        "--metadata",
        type=Path,
        default=DEFAULT_METADATA_CSV,
        help=(
            f"Metadata CSV mapping parish_normalized to parish_id "
            "(default: {DEFAULT_METADATA_CSV})"
        )
    )
    parser.add_argument(
        "--raw",
        action="store_true",
        help="Use row_data instead of row_data_filled",
    )
    parser.add_argument(
        "--filter-col-types",
        type=str,
        default="",
        help=(
            "Only include columns with type matching one listed here." \
            'Example (all column types): "toponyms,names,dates,numbers,other"'
            '\nDefault: ""'
        ),
    )
    args = parser.parse_args()

    column_filter = args.filter_col_types
    if column_filter == "":
        column_filter = None
    else:
        column_filter = set(column_filter.split(","))


    assert args.truncate is None or args.truncate > 1, (
        "Error: -t/--truncate must be a positive integer."
    )

    parish_to_id = load_parish_to_id(args.metadata)
    jsonl_path = find_parish_jsonl(args.input_dir, args.book, parish_to_id)
    events = load_page_events(
        jsonl_path, args.book, args.page_n, args.side, args.direction
    )

    assert len(events) > 0, (
        f"No events found for ({args.book}, page={args.page_n}, "
        f"side={args.side}, direction={args.direction}) in {jsonl_path}"
    )

    print(
        build_markdown_table(
            events,
            truncate=args.truncate,
            use_raw=args.raw,
            column_filter=column_filter,
        )
    )


if __name__ == "__main__":
    main()
