#!/usr/bin/env python

import argparse
import sys
from collections import defaultdict
from pathlib import Path

import orjson as json
from tqdm import tqdm

from src.toponym_column_detection_llm import (
    ToponymColumnDetectionConfig,
    create_client,
    find_toponym_columns_batch,
)
from src.toponym_column_detection_utils import (
    load_events,
    categorize_toponym_columns,
    transpose_page_table,
)

MAX_MEAN_N_WORDS = 3.0
MIN_MEAN_VALUE_LEN = 2.5
TEST_N_FILES = 5
OUTPUT_COLUMNS = [
    "row_data",
    "row_data_filled",
    "possibly_related_toponyms",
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
    "is_ap",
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
]


argparser = argparse.ArgumentParser()
argparser.add_argument(
    "-i", "--input-dir", required=True, type=Path,
    help="e.g. outputs/json/all_migration_events_parish_splits/",
)
argparser.add_argument(
    "-o", "--output-dir", required=True, type=Path,
    help="e.g. outputs/toponym_cols/parishes",
)
argparser.add_argument(
    "--test", action="store_true",
    help=(
        f"process only the {TEST_N_FILES} smallest files and write "
        "the results to OUTPUT_DIR/test, overwriting existing results there"
    ),
)

def main():
    args = argparser.parse_args()
    
    config = ToponymColumnDetectionConfig(
        model="Qwen/Qwen3.8-27B",
        max_mean_n_words=MAX_MEAN_N_WORDS,
        min_mean_alphabetic_value_len=MIN_MEAN_VALUE_LEN,
        enable_thinking=False,

    )
    output_dir = args.output_dir / "test" if args.test else args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    leftovers_path = output_dir / "leftover_toponym_cols.json"
    leftovers = (
        json.loads(leftovers_path.read_bytes())
        if leftovers_path.exists() and not args.test
        else {}
    )
    jsonl_files = sorted(
        args.input_dir.glob("*.jsonl"),
        key=lambda x: x.stat().st_size,
        reverse=True
    )
    if args.test:
        jsonl_files = jsonl_files[:TEST_N_FILES]
    else:
        n_files = len(jsonl_files)
        jsonl_files = [
            path for path in jsonl_files
            if not (output_dir / f"{path.stem}.jsonl").exists()
        ]
        print(f"skipping {n_files - len(jsonl_files)} files with existing output")
    
    if not jsonl_files:
        print("nothing to process")
        sys.exit(0)
    
    client = create_client(config)
    
    for events_path in tqdm(jsonl_files):
        output_path = output_dir / f"{events_path.stem}.jsonl"
        events = load_events(events_path)
    
        groups = defaultdict(list)
        for e in events:
            e["possibly_related_toponyms"] = []
            if e.get("has_information") is not True:
                continue
            key = (e.get("book"), e.get("page_n"), e.get("side"), e.get("in/out"))
            if None in key:
                continue
            groups[key].append(e)
    
        pages_filled = [
            transpose_page_table(
                [e.get("row_data_filled") or [] for e in members]
            )
            for members in groups.values()
        ]
        toponym_cols_per_page = find_toponym_columns_batch(
            pages_filled, config, client
        )
    
        leftovers_updated = False
        for (group_key, members), toponym_cols in zip(
            groups.items(), toponym_cols_per_page
        ):
            toponyms = categorize_toponym_columns(
                toponym_cols,
                members[0].get("col_names_categorized") or [],
            )
            matched_cols = {col_idx for col_idx, _ in toponyms}
            page_leftovers = [
                col_idx for col_idx in toponym_cols if col_idx not in matched_cols
            ]
            if page_leftovers:
                book, page_n, side, direction = group_key
                leftovers[f"{book}/{page_n}/{side}/{direction}"] = page_leftovers
                leftovers_updated = True
            for e in members:
                row = e.get("row_data_filled") or []
                e["possibly_related_toponyms"] = [
                    [col_idx, row[col_idx] if col_idx < len(row) else "", category]
                    for col_idx, category in toponyms
                ]
    
        tmp_path = output_path.with_name(output_path.name + ".tmp")
        with open(tmp_path, "wb") as fp:
            for e in events:
                fp.write(json.dumps({k: e.get(k) for k in OUTPUT_COLUMNS}) + b"\n")
        tmp_path.replace(output_path)

        if leftovers_updated:
            leftovers_tmp = leftovers_path.with_name(leftovers_path.name + ".tmp")
            leftovers_tmp.write_bytes(
                json.dumps(leftovers, option=json.OPT_INDENT_2)
            )
            leftovers_tmp.replace(leftovers_path)

if __name__ == "__main__":
    main()
