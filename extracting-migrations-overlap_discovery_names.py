#!/usr/bin/env python3
import argparse
from pathlib import Path

from rapidfuzz import fuzz
from tqdm.cli import tqdm

from src.duplicate_page_discovery_names import DuplicateConfig, process_parish


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Process parish migration events for duplicates using name "
            "columns with page-level fuzz.ratio fallback"
        )
    )

    parser.add_argument(
        "--input-dir",
        type=Path,
        default=Path("outputs/json/all_migration_events_parish_splits"),
        help="Input directory containing JSONL files to process",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(
            "outputs/json/all_migration_events_parish_splits_duplicate_info/"
        ),
        help="Output directory for results",
    )
    parser.add_argument(
        "--scorer",
        type=str,
        default="ratio",
        help="Fuzzy matching scorer for name columns (default: ratio)",
    )
    parser.add_argument(
        "--scorer-threshold",
        type=int,
        default=75,
        help="Threshold for fuzzy matching (0-100, default: 75)",
    )
    parser.add_argument(
        "--fallback-threshold",
        type=int,
        default=None,
        help=(
            "Threshold for page-level fuzz.ratio fallback when names column "
            "is missing (default: uses --scorer-threshold)"
        ),
    )
    parser.add_argument(
        "--min-names-chars",
        type=int,
        default=10,
        help=(
            "Minimum character length of names column before falling back to "
            "page-level matching (default: 10)"
        ),
    )
    parser.add_argument(
        "--max-year-difference",
        type=int,
        default=0,
        help=(
            "Maximum allowed year difference between book year ranges and "
            "page year predictions (default: 0)"
        ),
    )
    parser.add_argument(
        "--min-info-count",
        type=int,
        default=0,
        help=(
            "Minimum number of events with has_information==True required on a "
            "page for matching (default: 0)"
        ),
    )
    parser.add_argument(
        "--min-year",
        type=int,
        default=1600,
        help="Minimum valid year (default: 1600)",
    )
    parser.add_argument(
        "--max-year",
        type=int,
        default=1980,
        help="Maximum valid year (default: 1980)",
    )
    parser.add_argument(
        "--join-char",
        type=str,
        default="|",
        help='Character used for joining strings (default: "|")',
    )
    parser.add_argument("--allow-invalid-years", action="store_true")
    parser.add_argument("--allow-unknown-directions", action="store_true")
    parser.add_argument("--use-filled-values", action="store_true")

    return parser.parse_args()


def main():
    args = parse_args()

    scorer = getattr(fuzz, args.scorer)
    valid_year_bounds = (args.min_year, args.max_year)
    row_data_col = "row_data_filled" if args.use_filled_values else "row_data"

    config = DuplicateConfig(
        scorer=scorer,
        threshold=args.scorer_threshold,
        fallback_scorer=fuzz.ratio,
        fallback_threshold=args.fallback_threshold,
        min_names_chars=args.min_names_chars,
        max_year_diff=args.max_year_difference,
        valid_year_prediction_bounds=valid_year_bounds,
        allow_invalid_years=args.allow_invalid_years,
        allow_unknown_directions=args.allow_unknown_directions,
        min_info_count=args.min_info_count,
        join_char=args.join_char,
        row_data_column=row_data_col,
        strict_directions=frozenset(("in", "out")),
    )

    jsonls = tuple(sorted(args.input_dir.glob("*.jsonl")))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for parish_jsonl in tqdm(jsonls):
        process_parish(parish_jsonl, args.output_dir, config)


if __name__ == "__main__":
    main()
