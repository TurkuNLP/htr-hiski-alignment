#!/usr/bin/env python3
import argparse
import json
from pathlib import Path
from src.get_book_page import (
    DEFAULT_METADATA_CSV,
    find_parish_jsonl,
    load_page_events,
    load_parish_to_id,
)

DEFAULT_EXCLUDED_COLS = {"book", "page_n", "side", "in/out"}


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Print the JSONL events belonging to a single migration book page."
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
        "-c",
        "--cols",
        type=str,
        default=None,
        help=(
            "Comma-separated JSON fields to print, "
            "e.g. row_data,possibly_related_toponyms "
            "(default: all fields except book, page_n, side, in/out)"
        ),
    )
    parser.add_argument(
        "--metadata",
        type=Path,
        default=DEFAULT_METADATA_CSV,
        help=(
            f"Metadata CSV mapping parish_normalized to parish_id "
            "(default: {DEFAULT_METADATA_CSV})",
        )
    )
    parser.add_argument(
        "-p",
        "--pretty",
        action="store_true",
        help="Pretty-print each JSON event with indentation",
    )
    args = parser.parse_args()

    parish_to_id = load_parish_to_id(args.metadata)
    jsonl_path = find_parish_jsonl(args.input_dir, args.book, parish_to_id)
    events = load_page_events(
        jsonl_path, args.book, args.page_n, args.side, args.direction
    )

    assert len(events) > 0, (
        f"No events found for ({args.book}, page={args.page_n}, "
        f"side={args.side}, direction={args.direction}) in {jsonl_path}"
    )

    cols_to_print = (
        [col.strip() for col in args.cols.split(",") if col.strip()]
        if args.cols
        else [col for col in events[0] if col not in DEFAULT_EXCLUDED_COLS]
    )

    indent = 2 if args.pretty else None
    for event in events:
        filtered = {col: event.get(col) for col in cols_to_print}
        print(json.dumps(filtered, ensure_ascii=False, indent=indent))

    print(len(events), "events in", jsonl_path)


if __name__ == "__main__":
    main()
