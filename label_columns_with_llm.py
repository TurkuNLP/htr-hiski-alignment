#!/usr/bin/env python3
"""Label all table columns per page for each parish using the page-level LLM."""

import argparse
from collections import defaultdict
from pathlib import Path
import sys

import orjson as json
from tqdm import tqdm

from src.toponym_column_detection_utils import (
    load_events,
    transpose_page_table,
)
from src.page_level_column_labeling_llm import (
    ToponymColumnDetectionConfig,
    create_client,
    find_toponym_columns_batch,
)

TEST_N_FILES = 5


def select_parish_files(
    input_dir: Path,
    output_dir: Path,
    test_mode: bool,
    test_parishes: str | None,
) -> list[Path]:
    all_files = sorted(
        input_dir.glob("*.jsonl"),
        key=lambda path: path.stat().st_size,
        reverse=True,
    )

    if test_parishes:
        requested_ids = [
            pid.strip() for pid in test_parishes.split(",") if pid.strip()
        ]
        by_parish_id = {
            path.stem.split("_")[0]: path for path in all_files
        }
        selected = []
        for pid in requested_ids:
            if pid in by_parish_id:
                selected.append(by_parish_id[pid])
            else:
                print(
                    f"warning: parish id {pid!r} not found in {input_dir}",
                    file=sys.stderr,
                )
        return selected

    if test_mode:
        return all_files[:TEST_N_FILES]

    remaining = [
        path for path in all_files
        if not (output_dir / f"{path.stem}.json").exists()
    ]
    skipped = len(all_files) - len(remaining)
    print(f"skipping {skipped} files with existing output")
    return remaining

def get_group_key(event: dict) -> tuple:
    return (
        event.get("book"),
        event.get("page_n"),
        event.get("side"),
        event.get("in/out"),
    )
    

def format_group_key(group_key: tuple) -> str:
    book, page_n, side, direction = group_key
    return f"{book}/{page_n}/{side}/{direction}"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Label page columns per parish with the page-level LLM."
    )
    parser.add_argument(
        "-i",
        "--input-dir",
        required=True,
        type=Path,
        help="Directory with parish event JSONLs",
    )
    parser.add_argument(
        "-o",
        "--output-dir",
        required=True,
        type=Path,
        help="Directory to write per-parish column label JSON files",
    )
    parser.add_argument(
        "--test",
        action="store_true",
        help=(
            f"Process only the {TEST_N_FILES} largest files and write results "
            "to OUTPUT_DIR/test, overwriting existing test outputs"
        ),
    )
    parser.add_argument(
        "--test-parishes",
        type=str,
        default=None,
        help=(
            "Comma-separated parish IDs to test. Results written "
            "to OUTPUT_DIR/test. Overwrites existing test outputs"
        ),
    )
    args = parser.parse_args()

    is_test = args.test or bool(args.test_parishes)
    output_dir = args.output_dir / "test" if is_test else args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    jsonl_files = select_parish_files(
        input_dir=args.input_dir,
        output_dir=output_dir,
        test_mode=args.test,
        test_parishes=args.test_parishes,
    )
    if not jsonl_files:
        print("nothing to process")
        sys.exit(0)

    config = ToponymColumnDetectionConfig(
        model="Qwen/Qwen3.8-27B",
        enable_thinking=False,
    )
    client = create_client(config)

    for events_path in tqdm(jsonl_files):
        output_path = output_dir / f"{events_path.stem}.json"
        events = load_events(events_path)

        groups = defaultdict(list)
        skipped_keys = set()
        for event in events:
            if event.get("has_information") is not True:
                continue
            group_key = get_group_key(event)
            if None in group_key:
                if group_key not in skipped_keys:
                    skipped_keys.add(group_key)
                    print("Skipping group with incomplete key:", group_key)
                continue
            groups[group_key].append(event)

        pages_filled = [
            transpose_page_table([event["row_data_filled"] for event in members])
            for members in groups.values()
        ]
        labels_per_page = find_toponym_columns_batch(
            pages_filled, config, client
        )

        parish_labels = {
            format_group_key(group_key): page_labels
            for group_key, page_labels in zip(groups.keys(), labels_per_page)
        }

        tmp_path = output_path.with_name(output_path.name + ".tmp")
        tmp_path.write_bytes(
            json.dumps(parish_labels, option=json.OPT_INDENT_2)
        )
        tmp_path.replace(output_path)


if __name__ == "__main__":
    main()
