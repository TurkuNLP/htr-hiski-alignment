from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
from rapidfuzz import fuzz, process

from src.duplicate_page_discovery import (
    DuplicateConfig as BaseDuplicateConfig,
    PageKey,
    apply_duplicate_flags,
    books_years_overlap,
    build_valid_direction_pairs,
    compute_book_order,
    group_by_direction,
    group_by_direction_and_year,
    group_pages_by_book,
    load_parish_df,
    parse_year,
    select_year_eligible,
    write_parish_jsonl,
    year_inside_valid_bounds,
)


@dataclass(frozen=True)
class DuplicateConfig(BaseDuplicateConfig):
    fallback_scorer: Callable = fuzz.ratio
    fallback_threshold: float | None = None
    name_column_type: str = "names"
    min_names_chars: int = 10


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
            row[idx]
            for row in rows
            if row
            for idx in name_cols
            if idx < len(row) and row[idx] and row[idx].strip() != ""
        ]
        p["names_text"] = join_char.join(name_cells)
        p["has_names"] = (
            bool(name_cols) and len(p["names_text"]) >= config.min_names_chars
        )
    return pages


def _score_block(
    sim: np.ndarray,
    ref_indices: np.ndarray,
    cand_indices: np.ndarray,
    ref_pages: list[dict],
    cand_pages: list[dict],
    text_key: str,
    scorer: Callable,
    threshold: float,
    workers: int,
) -> None:
    if len(ref_indices) == 0 or len(cand_indices) == 0:
        return
    sub = process.cdist(
        [ref_pages[i][text_key] for i in ref_indices],
        [cand_pages[j][text_key] for j in cand_indices],
        scorer=scorer,
        score_cutoff=threshold,
        workers=workers,
    )
    sim[np.ix_(ref_indices, cand_indices)] = sub


def page_similarity_matrix(
    ref_pages: list[dict], cand_pages: list[dict], config: DuplicateConfig
) -> np.ndarray:
    """
    Compare name columns when both pages have them; otherwise fall back to
    full-page comparison with config.fallback_scorer.
    """
    sim = np.zeros((len(ref_pages), len(cand_pages)))
    fallback_thr = (
        config.fallback_threshold
        if config.fallback_threshold is not None
        else config.threshold
    )

    ref_has = np.array([p["has_names"] for p in ref_pages], dtype=bool)
    cand_has = np.array([p["has_names"] for p in cand_pages], dtype=bool)

    ref_names_idx = np.where(ref_has)[0]
    ref_full_idx = np.where(~ref_has)[0]
    cand_names_idx = np.where(cand_has)[0]
    cand_full_idx = np.where(~cand_has)[0]
    all_cand_idx = np.arange(len(cand_pages))

    _score_block(
        sim,
        ref_names_idx,
        cand_names_idx,
        ref_pages,
        cand_pages,
        "names_text",
        config.scorer,
        config.threshold,
        config.n_workers,
    )
    _score_block(
        sim,
        ref_names_idx,
        cand_full_idx,
        ref_pages,
        cand_pages,
        "text",
        config.fallback_scorer,
        fallback_thr,
        config.n_workers,
    )
    _score_block(
        sim,
        ref_full_idx,
        all_cand_idx,
        ref_pages,
        cand_pages,
        "text",
        config.fallback_scorer,
        fallback_thr,
        config.n_workers,
    )
    return sim


def match_ref_group_to_candidates(
    ref_group: list[dict],
    year_eligible_cands: list[dict],
    config: DuplicateConfig,
    duplicate_page_matches: dict[PageKey, list],
) -> None:
    """Score one reference group against candidates and record matches."""
    sim_m = page_similarity_matrix(ref_group, year_eligible_cands, config)
    fallback_thr = (
        config.fallback_threshold
        if config.fallback_threshold is not None
        else config.threshold
    )
    ref_has = np.array([p["has_names"] for p in ref_group], dtype=bool)

    for cand_i, cand_page in enumerate(year_eligible_cands):
        scores = sim_m[:, cand_i]
        if cand_page["has_names"]:
            thresh = np.where(ref_has, config.threshold, fallback_thr)
        else:
            thresh = fallback_thr
        above = np.where(scores >= thresh)[0]
        if len(above) == 0:
            continue
        above = above[np.argsort(-scores[above])]

        page_key = (
            cand_page["book"],
            cand_page["page_n"],
            cand_page["side"],
        )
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
    # Exclude pages with too little info or no fallback text to avoid
    # rapidfuzz.fuzz.ratio("", "") == 100.0 on empty pages.
    pages_to_compare = [p for p in pages if len(p["text"]) > 0]
    if config.min_info_count > 0:
        pages_to_compare = [
            p
            for p in pages_to_compare
            if p["info_count"] >= config.min_info_count
        ]
    if config.allow_invalid_years is False:
        pages_to_compare = [
            p
            for p in pages_to_compare
            if year_inside_valid_bounds(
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
        # Skip pages already marked as duplicates so duplicate_of always
        # points to a non-duplicate page.
        ref_pages = [
            p
            for p in book_to_pages[ref_book]
            if (p["book"], p["page_n"], p["side"])
            not in duplicate_page_matches
        ]
        if not ref_pages:
            continue
        ref_by_dir_year = group_by_direction_and_year(ref_pages)

        for cand_book in book_order[i + 1 :]:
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
                valid_direction_pairs=valid_direction_pairs,
            )

    return duplicate_page_matches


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
