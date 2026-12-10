import csv
from itertools import zip_longest
import re
from collections import defaultdict
from pathlib import Path
import pandas as pd
from natsort import natsorted
from tqdm.cli import tqdm
from src.csv_pages_to_names import read_files_to_pages

DOCTYPES = ("muuttaneet", "sekalaiset")
PAGE_SIDE_PATTERN = re.compile(r".*_(.*?)_(right|left)_.*?.csv")

BOOK_COLUMNS = [
    "source",
    "book",
    "side",
    "in_out",
    "img_range_start",
    "img_range_end",
]

## Metadata


def load_single_table_books(metadata_path):
    metadata = pd.read_csv(metadata_path)
    metadata["book"] = (
        metadata["parish_normalized"].astype(str)
        + "_"
        + metadata["doctype"].astype(str)
        + "_"
        + metadata["year_start"].astype(str)
        + "-"
        + metadata["year_end"].astype(str)
        + "_"
        + metadata["source"].astype(str)
    )
    # Unprinted books (print is NaN) with side=="both" are two independent
    # facing pages sharing a direction, not one table split across two pages.
    return metadata[(metadata["side"] == "both") & (metadata["print"].notna())]


## Locating files


def parse_book_name(book):
    doctype = next((d for d in DOCTYPES if d in book), None)
    if doctype is None:
        raise ValueError(f"Unknown doctype in book name: {book}")

    book_split = book.split(doctype)
    parish = book_split[0][:-1]  # drop trailing underscore
    years = book_split[1].split("_")[1]
    year_start, year_end = years.split("-")
    return parish, doctype, year_start, year_end


def find_book_files(
    input_dir, book, source, side, img_range_start, img_range_end
):
    parish, doctype, year_start, year_end = parse_book_name(book)
    book_directory = (
        Path(input_dir)
        / parish
        / f"{doctype}_{year_start}-{year_end}_{source}"
    )

    side_filter = "" if side == "both" else side
    image_range = range(img_range_start, img_range_end + 1)

    found_files = natsorted(
        map(str, book_directory.glob(f"*{side_filter}*.csv"))
    )
    return [f for f in found_files if int(f.split("_")[-3]) in image_range]


def collect_files_to_fix(books, input_dir):
    files_to_fix = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))

    rows = books[BOOK_COLUMNS].to_records(index=False)
    for source, book, side, in_out, range_start, range_end in tqdm(rows):
        found_files = find_book_files(
            input_dir, book, source, side, range_start, range_end
        )
        files_to_fix[book][f"{range_start}-{range_end}"][in_out] += found_files

    return files_to_fix


## Merging pages


def read_pages(file_paths):
    return dict(zip(file_paths, read_files_to_pages(file_paths)))


def group_paths_by_page(file_paths):
    pages = defaultdict(lambda: {"left": [], "right": []})
    for path in dict.fromkeys(file_paths):
        match = PAGE_SIDE_PATTERN.search(path)
        page_number = int(match.group(1))
        side = match.group(2)
        pages[page_number][side].append(path)
    return pages


def _pad_row(row, target_cols: int) -> list[str]:
    cells = list(row[0]) if row is not None else []
    if len(cells) < target_cols:
        cells.extend([""] * (target_cols - len(cells)))
    return cells


def merge_rows(left_page, right_page):
    left_cols = max((len(row[0]) for row in left_page), default=0)
    right_cols = max((len(row[0]) for row in right_page), default=0)

    merged = []
    for row_idx, (left_row, right_row) in enumerate(
        zip_longest(left_page, right_page)
    ):
        left_cells = _pad_row(left_row, left_cols)
        right_cells = _pad_row(right_row, right_cols)
        meta_row = left_row if left_row is not None else right_row
        merged.append((left_cells + right_cells, meta_row[1], row_idx))
    return merged


def _pick_fullest(paths: list[str], pages_map: dict) -> str:
    def score(path: str) -> tuple[int, int]:
        rows = pages_map[path]
        n_chars = sum(len(str(cell).strip()) for row in rows for cell in row[0])
        return (n_chars, len(rows))

    return max(paths, key=score)


def _rename_side(path: str, old_side: str, new_side: str = "both") -> str:
    src = Path(path)
    return str(src.with_name(src.name.replace(f"_{old_side}_", f"_{new_side}_")))


def merge_sides(file_paths):
    pages_by_num = group_paths_by_page(file_paths)
    left_files = [
        path for sides in pages_by_num.values() for path in sides["left"]
    ]
    right_files = [
        path for sides in pages_by_num.values() for path in sides["right"]
    ]

    left_pages = read_pages(left_files)
    right_pages = read_pages(right_files)

    merged_pages = {}
    for sides in pages_by_num.values():
        left_list = sides["left"]
        right_list = sides["right"]

        if left_list and right_list:
            lf = _pick_fullest(left_list, left_pages)
            rf = _pick_fullest(right_list, right_pages)
            rows = merge_rows(left_pages[lf], right_pages[rf])
            merged_pages[_rename_side(lf, "left")] = rows
        elif left_list:
            for lf in left_list:
                merged_pages[_rename_side(lf, "left")] = left_pages[lf]
        elif right_list:
            for rf in right_list:
                merged_pages[_rename_side(rf, "right")] = right_pages[rf]

    return merged_pages


## Output


def to_output_path(path, input_dir, output_dir):
    return Path(output_dir) / Path(path).relative_to(input_dir)


def write_page(path, rows, delimiter=","):
    with open(path, "w") as fp:
        csv.writer(fp, delimiter=delimiter, lineterminator="\n").writerows(
            [row[0] for row in rows]
        )


def replace_with_merged(original_files, input_dir, output_dir):
    unique_originals = list(dict.fromkeys(original_files))
    merged_pages = merge_sides(unique_originals)

    for original_file in unique_originals:
        to_output_path(original_file, input_dir, output_dir).unlink()

    for path, rows in merged_pages.items():
        write_page(to_output_path(path, input_dir, output_dir), rows)
