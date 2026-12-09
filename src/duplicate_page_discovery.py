from collections import defaultdict
from dataclasses import dataclass
from itertools import product
import json
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
from rapidfuzz import distance, process

# Config
PageKey = tuple[str, int, str]


@dataclass(frozen=True)
class DuplicateConfig:
    """
    threshold scale must match the scorer:
      normalized scorers (e.g. distance.Levenshtein.normalized_similarity) -> 0.0-1.0
      fuzz.* scorers (e.g. fuzz.ratio, fuzz.token_sort_ratio)              -> 0-100
    """

    max_year_diff: int = 0
    valid_year_prediction_bounds: tuple = (1500, 1980)
    allow_invalid_years: bool = True
    threshold: float = 0.6
    scorer: Callable = distance.Levenshtein.normalized_similarity
    max_duplicate_of_entries: int = 3
    all_directions: frozenset[str] = frozenset((
        "in", "out", "both", "?", "out:?", "abroad", "out:abroad"
    ))
    strict_directions: frozenset[str] = frozenset(("in", "out"))
    allow_unknown_directions: bool = True
    min_info_count: int = 1
    min_names_chars: int = 10
    join_char: str = ""
    n_workers: int = -1
    row_data_column: str = "row_data"
    name_column_type: str = "names"
    output_columns: tuple = (
        "row_data",
        "row_data_filled",
        "col_names",
        "col_names_categorized",
        "has_information",
        "year_prediction",
        "book_year_start",
        "book_year_end",
        "duplicate",
        "duplicate_of",
        "page_n",
        "file_row",
        "in/out",
        "side",
        "parish_id",
        "book",
        "doctype",
        "print_type",
        "book_source",
        "is_ap",
        "image_range_start",
        "image_range_end",
        "file_path",
        "col_labels",
        "toponyms"
    )


# Data loading
def load_used_data(
    directions_csv: str | Path, book_ids_json: str | Path
) -> tuple[pd.DataFrame, dict]:
    book_migration_directions = pd.read_csv(directions_csv)
    with open(book_ids_json, "r") as fp:
        book_id_to_info = json.load(fp)
    return book_migration_directions, book_id_to_info


def load_parish_df(parish_jsonl: str | Path) -> pd.DataFrame:
    parish_df = pd.read_json(parish_jsonl, lines=True)
    parish_df["duplicate"] = False
    parish_df["duplicate_of"] = None
    return parish_df


# Duplicate discovery preparations
def directions_eligible(
    direction_1: str,
    direction_2: str,
    strict_directions: set,
    allow_unknown_directions: bool,
) -> bool:
    """
    False only for two different strict_directions and unknown directions if
    unknown directions allowed. If unknown directions not allowed, True only
    for two same strict_directions.
    """
    if allow_unknown_directions:
        return not (
            direction_1 in strict_directions
            and direction_2 in strict_directions
            and direction_1 != direction_2
        )
    else:
        return (
            direction_1 in strict_directions
            and direction_2 in strict_directions
            and direction_1 == direction_2
        )


def build_valid_direction_pairs(
    all_directions,
    strict_directions={"in", "out"},
    allow_unknown_directions=True,
) -> set[tuple[str, str]]:
    return {
        (direction_1, direction_2)
        for direction_1, direction_2 in product(all_directions, repeat=2)
        if directions_eligible(
            direction_1,
            direction_2,
            strict_directions=strict_directions,
            allow_unknown_directions=allow_unknown_directions,
        )
    }


def group_pages_by_book(pages: list[dict]) -> dict[str, list[dict]]:
    book_to_pages: dict[str, list] = defaultdict(list)
    for p in pages:
        book_to_pages[p["book"]].append(p)
    return book_to_pages


def group_by_direction_and_year(
    ref_pages: list[dict],
) -> dict[tuple[str, int], list[dict]]:
    grouped: dict[tuple[str, int], list] = defaultdict(list)
    for ref_p in ref_pages:
        grouped[(ref_p["in_out"], ref_p["year_prediction"])].append(ref_p)
    return grouped


def group_by_direction(
    cand_pages: list[dict],
) -> dict[str, list[dict]]:
    by_dir: dict[str, list] = defaultdict(list)
    for page in cand_pages:
        by_dir[page["in_out"]].append(page)

    return by_dir


def parse_year(value) -> int | None:
    if value is None or pd.isna(value):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def extract_name_col_indices(
    col_labels: dict, column_type: str
) -> list[int]:
    indices = []
    for col_key, meta in col_labels.items():
        if (meta or {}).get("column_type") == column_type:
            indices.append(int(col_key.split("_")[1]))
    return sorted(indices)


def _first_label_dict(col_labels_series) -> dict:
    for entry in col_labels_series:
        if isinstance(entry, dict) and entry:
            return entry
    return {}


def build_page_records(
    parish_df: pd.DataFrame, config: DuplicateConfig, join_char: str = ""
) -> list[dict]:
    """
    One record per (book, page_n, side) with both full-page text and
    name-column text (when available and >= config.min_names_chars).
    """
    row_data_column = config.row_data_column
    aggregated = parish_df.groupby(
        ["book", "page_n", "side"], as_index=False
    ).agg(
        book_source=("book_source", "first"),
        is_ap=("is_ap", "first"),
        in_out=("in/out", "first"),
        year_prediction=("year_prediction", "first"),
        book_year_start=("book_year_start", "first"),
        book_year_end=("book_year_end", "first"),
        info_count=("has_information", "sum"),
        col_labels=("col_labels", _first_label_dict),
        rows=(row_data_column, list),
        row_indices=("row_data", lambda x: x.index.tolist()),
    )
    pages = aggregated.to_dict(orient="records")
    for p in pages:
        p["book_year_start"] = parse_year(p["book_year_start"])
        p["book_year_end"] = parse_year(p["book_year_end"])
        rows = p.pop("rows")
        col_labels = p.pop("col_labels")

        full_cells = [
            val
            for row in rows
            if row
            for val in row
            if val and val.strip() != ""
        ]
        p["text"] = join_char.join(full_cells)

        name_cols = extract_name_col_indices(
            col_labels, config.name_column_type
        )
        name_cells = [
            row[idx] for row in rows if row for idx in name_cols
            if idx < len(row) and row[idx] and row[idx].strip() != ""
        ]
        p["names_text"] = join_char.join(name_cells)
        p["has_names"] = (
            bool(name_cols) and len(p["names_text"]) >= config.min_names_chars
        )
    return pages



def compute_book_order(pages: list[dict]) -> list[str]:
    """AP books first, then non-AP books, each by descending info_count."""
    ap_counts: dict[str, int] = defaultdict(int)
    non_ap_counts: dict[str, int] = defaultdict(int)
    for p in pages:
        if p["is_ap"] is True:
            ap_counts[p["book"]] += p["info_count"]
        else:
            non_ap_counts[p["book"]] += p["info_count"]
    ap_order = sorted(ap_counts, key=lambda b: (-ap_counts[b], b))
    non_ap_order = sorted(non_ap_counts, key=lambda b: (-non_ap_counts[b], b))
    return ap_order + non_ap_order


# Similarity
def page_similarity_matrix(
    ref_pages: list[dict], cand_pages: list[dict], config: DuplicateConfig
) -> np.ndarray:
    """
    (len(ref_pages), len(cand_pages)) similarity matrix; entries below
    config.threshold are 0.

    rapidfuzz.process.cdist scores the remainder with score_cutoff so
    unreachable pairs are rejected early.
    """
    sim = np.zeros((len(ref_pages), len(cand_pages)))

    ref_idx = np.arange(len(ref_pages))
    cand_idx = np.arange(len(cand_pages))

    sub = process.cdist(
        [ref_pages[i]["text"] for i in ref_idx],
        [cand_pages[j]["text"] for j in cand_idx],
        scorer=config.scorer,
        score_cutoff=config.threshold,
        workers=config.n_workers,
    )
    sim[np.ix_(ref_idx, cand_idx)] = sub
    return sim

def names_similarity_matrix(
    ref_pages: list[dict], cand_pages: list[dict], config: DuplicateConfig
) -> np.ndarray:
    """
    Similarity matrix using names_text for pairs where both pages have a
    valid names column; 0 elsewhere.
    """
    sim = np.zeros((len(ref_pages), len(cand_pages)))
    ref_idx = np.where([p["has_names"] for p in ref_pages])[0]
    cand_idx = np.where([p["has_names"] for p in cand_pages])[0]
    if len(ref_idx) == 0 or len(cand_idx) == 0:
        return sim

    sub = process.cdist(
        [ref_pages[i]["names_text"] for i in ref_idx],
        [cand_pages[j]["names_text"] for j in cand_idx],
        scorer=config.scorer,
        score_cutoff=config.threshold,
        workers=config.n_workers,
    )
    sim[np.ix_(ref_idx, cand_idx)] = sub
    return sim


def year_inside_valid_bounds(year, valid_year_bounds):
    if year is None:
        return False
    return (
        year >= valid_year_bounds[0]
        and year <= valid_year_bounds[1]
    )


def books_years_overlap(
    ref_pages: list[dict],
    cand_pages: list[dict],
    max_year_diff: int,
    allow_invalid_years: bool,
) -> bool:
    """True if book year ranges are within max_year_diff years."""

    # Set values to 0 if None or not found
    ref_start = ref_pages[0].get("book_year_start", 0) or 0
    ref_end = ref_pages[0].get("book_year_end", 0) or 0
    cand_start = cand_pages[0].get("book_year_start", 0) or 0
    cand_end = cand_pages[0].get("book_year_end", 0) or 0

    bounds = (ref_start, ref_end, cand_start, cand_end)
    if any(y <= 0 for y in bounds):
        return allow_invalid_years

    return (
        ref_start <= cand_end + max_year_diff
        and cand_start <= ref_end + max_year_diff
    )


# Duplicate discovery
def select_year_eligible(
    cand_dir_pages: list[dict],
    ref_year: int,
    max_year_diff: int,
    valid_year_bounds: tuple[int, int],
    allow_invalid_years: bool,
) -> list[dict]:
    # When invalid years are allowed, out-of-bounds years (e.g. 0) act as
    # wildcards that match any page year.
    if allow_invalid_years and not year_inside_valid_bounds(
        ref_year, valid_year_bounds
    ):
        return cand_dir_pages

    eligible = []
    for page in cand_dir_pages:
        cand_year = page["year_prediction"]
        if allow_invalid_years and not year_inside_valid_bounds(
            cand_year, valid_year_bounds
        ):
            eligible.append(page)
        elif abs(cand_year - ref_year) <= max_year_diff:
            eligible.append(page)
    return eligible


def match_ref_group_to_candidates(
    ref_group: list[dict],
    year_eligible_cands: list[dict],
    config: DuplicateConfig,
    duplicate_page_matches: dict[PageKey, list],
) -> None:
    """
    Score one reference group against candidates and record matches in place.
    """
    whole_sim = page_similarity_matrix(ref_group, year_eligible_cands, config)
    names_sim = names_similarity_matrix(
        ref_group, year_eligible_cands, config
    )
    sim_m = np.maximum(whole_sim, names_sim)
    threshold = config.threshold

    for cand_i, cand_page in enumerate(year_eligible_cands):
        scores = sim_m[:, cand_i]
        above = np.where(scores >= threshold)[0]
        if len(above) == 0:
            continue
        above = above[np.argsort(-scores[above])]

        page_key = (cand_page["book"], cand_page["page_n"], cand_page["side"])
        for ref_i in above:
            ref_page = ref_group[ref_i]
            duplicate_page_matches[page_key].append(
                {
                    "book": ref_page["book"],
                    "page_n": ref_page["page_n"],
                    "side": ref_page["side"],
                    "similarity_score": float(scores[ref_i]),
                }
            )


def match_book_pair(
    ref_by_dir_year: dict[tuple[str, int], list[dict]],
    cand_pages: list[dict],
    config: DuplicateConfig,
    duplicate_page_matches: dict[PageKey, list],
    valid_direction_pairs: set,
) -> None:
    cand_by_dir = group_by_direction(cand_pages)

    for (ref_dir, ref_year), ref_group in ref_by_dir_year.items():
        for cand_dir, cand_dir_pages in cand_by_dir.items():
            if (ref_dir, cand_dir) not in valid_direction_pairs:
                continue
            year_eligible = select_year_eligible(
                cand_dir_pages,
                ref_year,
                max_year_diff=config.max_year_diff,
                valid_year_bounds=config.valid_year_prediction_bounds,
                allow_invalid_years=config.allow_invalid_years,
            )
            if not year_eligible:
                continue
            match_ref_group_to_candidates(
                ref_group, year_eligible, config, duplicate_page_matches
            )


def find_duplicate_pages(
    pages: list[dict], config: DuplicateConfig
) -> dict[PageKey, list[dict]]:
    """page_key -> matches accumulated across all ordered book pairs."""
    book_order = compute_book_order(pages)
    # Pages with no informative rows cannot produce meaningful duplicate matches
    # on either side so they are excluded from comparison
    # Exclude pages with no fallback text to avoid fuzz.ratio("", "") == 100.
    pages_to_compare = [p for p in pages if len(p["text"]) > 0]
    if config.min_info_count > 0:
        pages_to_compare = [
            p
            for p in pages_to_compare
            if p["info_count"] >= config.min_info_count
        ]
    # exclude pages with years out of bounds
    if config.allow_invalid_years is False:
        pages_to_compare = [
            p for p in pages_to_compare if year_inside_valid_bounds(
                p["year_prediction"], config.valid_year_prediction_bounds
            )
        ]

    book_to_pages = group_pages_by_book(pages_to_compare)
    duplicate_page_matches: dict[PageKey, list] = defaultdict(list)
    valid_direction_pairs = build_valid_direction_pairs(
        all_directions=config.all_directions,
        strict_directions=config.strict_directions,
        allow_unknown_directions=config.allow_unknown_directions,
    )

    for i, ref_book in enumerate(book_order[:-1]):
        # Skip pages already marked as duplicates to make duplicate_of always
        # points to a non-duplicate page.
        ref_pages = [
            p for p in book_to_pages[ref_book]
            if (p["book"], p["page_n"], p["side"])
            not in duplicate_page_matches
        ]
        if not ref_pages:
            continue
        ref_by_dir_year = group_by_direction_and_year(ref_pages)

        for cand_book in book_order[i + 1:]:
            cand_pages = book_to_pages[cand_book]
            if not cand_pages:
                continue
            if not books_years_overlap(
                ref_pages,
                cand_pages,
                max_year_diff=config.max_year_diff,
                allow_invalid_years=config.allow_invalid_years,
            ):
                continue
            match_book_pair(
                ref_by_dir_year=ref_by_dir_year,
                cand_pages=cand_pages,
                config=config,
                duplicate_page_matches=duplicate_page_matches,
                valid_direction_pairs=valid_direction_pairs
            )

    return duplicate_page_matches


# Handling results
def apply_duplicate_flags(
    parish_df: pd.DataFrame,
    pages: list[dict],
    duplicate_page_matches: dict[PageKey, list[dict]],
    max_entries: int,
) -> pd.DataFrame:
    page_key_to_row_indices = {
        (p["book"], p["page_n"], p["side"]): p["row_indices"] for p in pages
    }
    for page_key, matches in duplicate_page_matches.items():
        top_matches = sorted(matches, key=lambda x: -x["similarity_score"])[
            :max_entries
        ]
        row_indices = page_key_to_row_indices[page_key]
        parish_df.loc[row_indices, "duplicate"] = True
        for row_idx in row_indices:
            parish_df.at[row_idx, "duplicate_of"] = top_matches
    return parish_df


def write_parish_jsonl(
    parish_df: pd.DataFrame, output_path: str | Path, output_columns
) -> None:
    parish_df[output_columns].to_json(
        output_path, orient="records", lines=True, force_ascii=False
    )


# Orchestrating
def process_parish(
    parish_jsonl: str | Path,
    output_dir: str | Path,
    config: DuplicateConfig,
) -> None:
    parish_df = load_parish_df(parish_jsonl)
    p_id = parish_df.loc[0, "parish_id"]
    pages = build_page_records(parish_df, config, join_char=config.join_char)

    matches = find_duplicate_pages(pages, config)
    parish_df = apply_duplicate_flags(
        parish_df, pages, matches, config.max_duplicate_of_entries
    )
    output_columns = list(config.output_columns)

    write_parish_jsonl(
        parish_df,
        Path(output_dir) / f"{p_id}_migration_events.jsonl",
        output_columns=output_columns,
    )
