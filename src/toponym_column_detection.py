from typing import Sequence

import fastpercentile
import numpy as np
import rapidfuzz

from src.toponym_column_detection_utils import (
    column_mean_value_len,
    is_place_category,
    should_score_cell,
)


# Helper functions


def fill_values(column, values_to_fill={'"', "1o", "do", "Do", "jo", "J"}):
    filled_cells = []
    last_value = None
    for cell in column:
        cell = cell.strip()
        if cell == "":
            filled_cells.append(cell)
        elif cell in values_to_fill and last_value is not None:
            index = len(filled_cells) - 1
            while index >= 0 and filled_cells[index] == "":
                filled_cells[index] = last_value
                index -= 1
            filled_cells.append(last_value)
        else:
            filled_cells.append(cell)
            if cell not in values_to_fill:
                last_value = cell
    return filled_cells

def get_score_matrix(queries, choices, scorer, score_cutoff, workers):
    return rapidfuzz.process.cdist(
        queries, choices,
        scorer=scorer, score_cutoff=score_cutoff,
        workers=workers,
        dtype=np.float32
    )


def get_matches_from_matrix(queries, sim_m, choices_arr):
    best_idx = np.ascontiguousarray(sim_m).argmax(axis=1)
    best_scores = sim_m[np.arange(sim_m.shape[0]), best_idx]
    names = np.where(best_scores > 0, choices_arr[best_idx], "")
    return dict(zip(queries, zip(names, best_scores)))


def get_matches(queries, choices, scorer, score_cutoff, workers):
    sim_m = get_score_matrix(queries, choices, scorer, score_cutoff, workers)
    return get_matches_from_matrix(queries, sim_m, choices)


def aggregate_column_score(scores: np.ndarray, non_empty: np.ndarray, percentile=75) -> float:
    """
    Aggregate per-cell scores into a single column score.

    Uses the given percentile over non-empty cells, so that a column with a few
    high-scoring toponyms and many empty cells is not unfairly penalised, while
    a column with a few lucky matches among mostly non-toponyms does not score
    artificially high.
    """
    selected = scores[non_empty]
    if selected.size == 0:
        return 0.0
    return float(fastpercentile.percentile(selected, percentile))

def is_candidate(
    filled_col: Sequence[str],
    max_mean_n_words: float = 2.0,
    min_mean_alphabetic_value_len: float = 3.0,
    min_scorable_fraction: float = 0.25,
    isdigit_threshold: float = 0.5,
    min_cell_len: int = 2,
) -> bool:
    """
    Heuristic check that a column can be a toponym column before scoring.
    Matches is_candidate_column() in toponym_column_detection_llm.py.
    """
    non_empty = [c for c in filled_col if c]
    if not non_empty:
        return False

    n_scorable = sum(
        should_score_cell(c, isdigit_threshold, min_cell_len)
        for c in non_empty
    )
    if n_scorable / len(non_empty) < min_scorable_fraction:
        return False

    mean_n_words = sum(len(c.split()) for c in filled_col) / len(filled_col)
    if mean_n_words > max_mean_n_words:
        return False

    alphabetic = ["".join(filter(str.isalpha, c)) for c in filled_col]
    if column_mean_value_len(alphabetic) < min_mean_alphabetic_value_len:
        return False

    return True


def compute_column_features(
    filled_columns: list[list],
    value_pos: dict,
    toponym_best: np.ndarray,
    month_best: np.ndarray,
    marital_best: np.ndarray,
    max_mean_n_words: float = 2.0,
    min_mean_alphabetic_value_len: float = 3.0,
    candidate_mask: Sequence[bool] | None = None,
):
    if candidate_mask is None:
        candidate_mask = [
            is_candidate(
                filled_col,
                max_mean_n_words=max_mean_n_words,
                min_mean_alphabetic_value_len=min_mean_alphabetic_value_len,
            )
            for filled_col in filled_columns
        ]

    features = []
    for filled_col, candidate in zip(filled_columns, candidate_mask):
        if not candidate:
            features.append(
                {
                    "is_candidate": False,
                    "toponym_score": 0.0,
                    "month_score": 0.0,
                    "marital_status_score": 0.0,
                }
            )
            continue

        n = len(filled_col)
        non_empty = np.fromiter((bool(c) for c in filled_col), dtype=bool, count=n)
        flags = np.fromiter(
            (should_score_cell(c) for c in filled_col), dtype=bool, count=n
        )

        idx = np.fromiter(
            # Unknown or unscored cells select 0.0
            (value_pos.get(c, -1) for c in filled_col),
            dtype=np.intp, count=n
        )
        idx = np.where(flags, idx, -1)

        features.append(
            {
                "is_candidate": True,
                "toponym_score": aggregate_column_score(
                    toponym_best[idx], non_empty
                ),
                "month_score": aggregate_column_score(
                    month_best[idx], non_empty
                ),
                "marital_status_score": aggregate_column_score(
                    marital_best[idx], non_empty
                ),
            }
        )

    return features


def find_toponym_columns(
    column_features: Sequence,
    min_score: float = 0.5,
    gap_threshold: float = 0.1,
    marital_status_score_threshold: float = 0.75,
    month_score_threshold: float = 0.75,
):
    scores = np.array([f["toponym_score"] for f in column_features])
    sorted_indices = np.argsort(scores)[::-1]
    sorted_scores = scores[sorted_indices]

    selected = []
    for i, (idx, score) in enumerate(zip(sorted_indices, sorted_scores)):
        if not column_features[idx].get("is_candidate", True):
            continue
        if score < min_score:
            break
        if i > 0 and (sorted_scores[i - 1] - score) > gap_threshold:
            break

        # Filter away marital status column
        marital_status_score = column_features[idx]["marital_status_score"]
        if (
            marital_status_score > score
            or marital_status_score > marital_status_score_threshold
        ):
            continue
        # Filter away month column
        month_score = column_features[idx]["month_score"]
        if (
            month_score > score
            or month_score > month_score_threshold
        ):
            continue
        selected.append((int(idx), float(score)))

    return sorted(selected, key=lambda x: x[0])


def build_possibly_related_toponyms(
    group_toponym_cols: list[tuple],   # [(col_idx, score), …] — all found columns
    row_data_filled: list[str],
    col_names_categorized: list[str],
) -> list[list]:
    """
    Map found toponym columns onto the ordered list of place-categories from
    col_names_categorized.

    Rules:
    - place_categories  = ordered subset of col_names_categorized values that
                          are either "place" or starts with
                          "source"/"destination"
    - If place_categories is empty, no filtering is done and
      col_names_categorized[col_idx] used for each found column as before.
    - If len(found) > len(place_categories), the top-n by score (n =
      len(place_categories)) are kept and original left-to-right order
      is restored.
    - Categories are assigned positionally: 1st kept column becomes
      place_categories[0], etc.
    """
    def value_at(col_idx: int) -> str:
        return row_data_filled[col_idx] if col_idx < len(row_data_filled) else ""

    all_entries = [
        (col_idx, value_at(col_idx), score)
        for col_idx, score in group_toponym_cols
    ]

    place_categories = [
        category for category in col_names_categorized
        if is_place_category(category)
    ]

    if not place_categories:
        return [
            [
                col_idx,
                value,
                col_names_categorized[col_idx]
                    if col_idx < len(col_names_categorized) else "unknown",
                score,
            ]
            for col_idx, value, score in all_entries
        ]

    n = len(place_categories)

    if len(all_entries) > n:
        top_n_positions = sorted(
            range(len(all_entries)),
            key=lambda i: -all_entries[i][2],
        )[:n]
        selected = sorted(top_n_positions)
        filtered = [all_entries[i] for i in selected]
    else:
        filtered = all_entries

    return [
        [col_idx, value, place_categories[i], score]
        for i, (col_idx, value, score) in enumerate(filtered)
        if i < n
    ]

