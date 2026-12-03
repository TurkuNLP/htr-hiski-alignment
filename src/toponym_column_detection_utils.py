from functools import lru_cache
from itertools import combinations, zip_longest

import orjson as json


def load_events(path):
    with open(path, "rb") as fp:
        return [json.loads(line) for line in fp if line.strip()]


def transpose_page_table(page_data):
    return [
        list(col) for col in zip_longest(*page_data, fillvalue="")
    ]


def is_place_category(category: str) -> bool:
    return (
        category == "place"
        or category.startswith("source")
        or category.startswith("destination")
    )


def categorize_toponym_columns(
    toponym_cols: list[int], col_names_categorized: list[str]
) -> list[tuple[int, str]]:
    """
    Pair found columns with the place categories of the page by minimizing
    total column-index distance while preserving left-to-right order.
    If no place categories exist, pair categories right-to-left as fallback.
    """
    if not toponym_cols:
        return []

    sorted_cols = sorted(toponym_cols)
    place_slots = [
        (slot_idx, category)
        for slot_idx, category in enumerate(col_names_categorized)
        if is_place_category(category)
    ]

    if not place_slots:
        reversed_categories = list(reversed(col_names_categorized))
        paired_right_to_left = [
            (
                col_idx,
                reversed_categories[offset]
                if offset < len(reversed_categories)
                else "unknown",
            )
            for offset, col_idx in enumerate(reversed(sorted_cols))
        ]
        return list(reversed(paired_right_to_left))

    if len(sorted_cols) >= len(place_slots):
        matched_cols = min(
            combinations(sorted_cols, len(place_slots)),
            key=lambda candidate_cols: sum(
                abs(col_idx - slot_idx)
                for col_idx, (slot_idx, _) in zip(candidate_cols, place_slots)
            ),
        )
        return [
            (col_idx, category)
            for col_idx, (_, category) in zip(matched_cols, place_slots)
        ]

    matched_slots = min(
        combinations(place_slots, len(sorted_cols)),
        key=lambda candidate_slots: sum(
            abs(col_idx - slot_idx)
            for col_idx, (slot_idx, _) in zip(sorted_cols, candidate_slots)
        ),
    )
    return [
        (col_idx, category)
        for col_idx, (_, category) in zip(sorted_cols, matched_slots)
    ]


@lru_cache(maxsize=None)
def should_score_cell(cell: str, isdigit_threshold=0.5, min_len=2) -> bool:
    """
    Filter out cells that are unlikely to be toponyms regardless of content.
    """
    cell_len = len(cell)
    if cell_len < min_len:
        return False
    if cell.isdigit():
        return False
    if cell.isalpha():
        return True

    if sum(c.isdigit() for c in cell) / cell_len >= isdigit_threshold:
        return False

    return True


def column_mean_value_len(column):
    return sum(map(len, column)) / len(column)
