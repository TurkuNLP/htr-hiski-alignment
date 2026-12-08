#!/usr/bin/env python3
"""
Apply per-parish page-level LLM column labels back onto migration event JSONLs.
"""

import argparse
from pathlib import Path

import orjson as json
from tqdm import tqdm

from src.toponym_column_detection_utils import categorize_toponym_columns


def format_group_key(event: dict) -> str | None:
    book = event.get("book")
    page_n = event.get("page_n")
    side = event.get("side")
    direction = event.get("in/out")
    if None in (book, page_n, side, direction):
        return None
    return f"{book}/{page_n}/{side}/{direction}"


def toponym_col_indices(page_labels: dict[str, dict]) -> list[int]:
    indices = [
        int(col_id.split("_")[1])
        for col_id, info in page_labels.items()
        if info.get("is_toponym")
    ]
    return sorted(indices)


def match_parish_files(
    input_dir: Path, labels_dir: Path, allow_subset: bool
) -> list[tuple[Path, Path]]:
    event_by_stem = {p.stem: p for p in sorted(input_dir.glob("*.jsonl"))}
    label_by_stem = {p.stem: p for p in sorted(labels_dir.glob("*.json"))}

    missing_labels = sorted(event_by_stem.keys() - label_by_stem.keys())
    missing_events = sorted(label_by_stem.keys() - event_by_stem.keys())

    if missing_events:
        raise ValueError(
            f"Label files without matching event JSONLs: {missing_events[:10]}"
        )
    if missing_labels and not allow_subset:
        raise ValueError(
            f"Event JSONLs without matching label files: {missing_labels[:10]}"
        )

    stems = sorted(label_by_stem.keys())
    return [(event_by_stem[stem], label_by_stem[stem]) for stem in stems]


def apply_labels_to_parish(
    events_path: Path,
    labels_path: Path,
    output_path: Path,
    leftovers: dict[str, list[int]],
) -> None:
    page_labels_by_key = json.loads(labels_path.read_bytes())
    categorized_cache = {}
    tmp_path = output_path.with_name(output_path.name + ".tmp")

    with open(events_path, "rb") as src_fp, open(tmp_path, "wb") as dst_fp:
        for raw_line in src_fp:
            if not raw_line.strip():
                continue
            event = json.loads(raw_line)
            group_key = format_group_key(event)

            if event.get("has_information") is not True or group_key is None:
                event["col_labels"] = []
                event["toponyms"] = []
                dst_fp.write(json.dumps(event) + b"\n")
                continue

            if group_key not in page_labels_by_key:
                raise KeyError(
                    f"Group key {group_key!r} from {events_path.name} "
                    f"not found in {labels_path.name}"
                )

            page_labels = page_labels_by_key[group_key]
            event["col_labels"] = page_labels

            if group_key not in categorized_cache:
                detected_cols = toponym_col_indices(page_labels)
                col_categories = event.get("col_names_categorized") or []
                matched = categorize_toponym_columns(
                    detected_cols, col_categories
                )
                matched_indices = {col_idx for col_idx, _ in matched}
                page_leftovers = [
                    col_idx
                    for col_idx in detected_cols
                    if col_idx not in matched_indices
                ]
                if page_leftovers:
                    leftovers[group_key] = page_leftovers
                categorized_cache[group_key] = matched

            row = event.get("row_data_filled") or []
            event["toponyms"] = [
                [col_idx, row[col_idx] if col_idx < len(row) else "", category]
                for col_idx, category in categorized_cache[group_key]
            ]
            dst_fp.write(json.dumps(event) + b"\n")

    tmp_path.replace(output_path)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Apply page-level LLM column labels back onto event JSONLs."
    )
    parser.add_argument(
        "-i",
        "--input-dir",
        required=True,
        type=Path,
        help="Directory with parish event JSONLs",
    )
    parser.add_argument(
        "-l",
        "--labels-dir",
        required=True,
        type=Path,
        help="Directory with per-parish column label JSON files",
    )
    parser.add_argument(
        "-o",
        "--output-dir",
        required=True,
        type=Path,
        help="Directory to write labeled parish event JSONLs",
    )
    parser.add_argument(
        "--allow-subset",
        action="store_true",
        help="Allow labels-dir to contain only a subset of parishes",
    )
    args = parser.parse_args()

    file_pairs = match_parish_files(
        args.input_dir, args.labels_dir, allow_subset=args.allow_subset
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    leftovers = {}

    for events_path, labels_path in tqdm(file_pairs, desc="Applying labels"):
        output_path = args.output_dir / events_path.name
        apply_labels_to_parish(events_path, labels_path, output_path, leftovers)

    if leftovers:
        leftovers_path = args.output_dir / "leftover_toponym_cols.json"
        tmp_path = leftovers_path.with_name(leftovers_path.name + ".tmp")
        tmp_path.write_bytes(json.dumps(leftovers, option=json.OPT_INDENT_2))
        tmp_path.replace(leftovers_path)

    print(
        f"Applied labels to {len(file_pairs)} parishes -> {args.output_dir} "
        f"({len(leftovers)} pages with leftover toponym cols)"
    )


if __name__ == "__main__":
    main()
