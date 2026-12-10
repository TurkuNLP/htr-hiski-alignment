"""Helpers for loading a migration book page from parish JSONLs and formatting it as Markdown."""

import csv
from pathlib import Path

try:
    import orjson as json
except ImportError:
    import json

DEFAULT_METADATA_CSV = (
    Path(__file__).resolve().parent.parent
    / "outputs/csv/migration_books_metadata.csv"
)


def load_parish_to_id(
    metadata_csv: Path = DEFAULT_METADATA_CSV,
) -> dict[str, str]:
    parish_to_id: dict[str, str] = {}
    with open(metadata_csv, newline="", encoding="utf-8") as fp:
        for row in csv.DictReader(fp):
            norm = (row.get("parish_normalized") or "").strip()
            pid = (row.get("parish_id") or "").strip()
            if norm and pid:
                parish_to_id[norm] = pid
    return parish_to_id


def find_parish_jsonl(
    input_dir: Path, book: str, parish_to_id: dict[str, str]
) -> Path:
    """
    Match longest parish_normalized prefix so names with underscores resolve
    accurately.
    """
    matched_parish = None
    for parish in sorted(parish_to_id, key=len, reverse=True):
        if book == parish or book.startswith(f"{parish}_"):
            matched_parish = parish
            break

    if matched_parish is None:
        raise ValueError(
            f"Could not map book {book!r} to a parish in metadata CSV."
        )

    parish_id = parish_to_id[matched_parish]
    candidates = [
        input_dir / f"{parish_id}_migration_events.jsonl",
        input_dir / f"{parish_id}.jsonl",
        input_dir / f"{matched_parish}_migration_events.jsonl",
        input_dir / f"{matched_parish}.jsonl",
    ]
    for path in candidates:
        if path.exists():
            return path

    raise FileNotFoundError(
        f"No JSONL file found for book {book!r} (parish={matched_parish!r}, "
        f"parish_id={parish_id}) in {input_dir}"
    )


def load_page_events(
    jsonl_path: Path, book: str, page_n: int, side: str, direction: str
) -> list[dict]:
    events: list[dict] = []
    with open(jsonl_path, "rb") as fp:
        for line in fp:
            if not line.strip():
                continue
            e = json.loads(line)
            if (
                e.get("book") == book
                and e.get("page_n") == page_n
                and e.get("side") == side
                and e.get("in/out") == direction
            ):
                events.append(e)

    events.sort(
        key=lambda e: (e.get("file_row") is None, e.get("file_row", 0))
    )
    return events


def format_cell(
    value: object, truncate: int | None, whitespace_char: str = "·"
) -> str:
    text = (
        whitespace_char
        if value is None
        else " ".join(str(value).splitlines()).strip()
    )
    if truncate is not None and len(text) > truncate:
        text = (
            (text[: truncate - 1] + "…") if truncate > 1 else text[:truncate]
        )
    return text.replace("|", "\\|")


def build_markdown_table(
    events: list[dict],
    truncate: int | None = None,
    use_raw: bool = False,
    column_filter: set[str] | None = None,
) -> str:
    row_key = "row_data" if use_raw else "row_data_filled"

    col_names = next(
        (e.get("col_names") for e in events if e.get("col_names")),
        [],
    )
    max_row_len = max(
        (len(e.get(row_key) or []) for e in events),
        default=0,
    )
    n_cols = max(len(col_names), max_row_len)
    if n_cols == 0:
        return "(no columns on page)"

    if column_filter is not None:
        # Use first informative event's col_labels in case row 0 is empty.
        col_labels = next(
            (e.get("col_labels") for e in events if e.get("col_labels")),
            {},
        )
        included_cols = [
            i for i in range(n_cols)
            if (col_labels.get(f"col_{i}") or {}).get("column_type")
            in column_filter
        ]
        if not included_cols:
            return "(no columns match filter)"
    else:
        included_cols = list(range(n_cols))

    headers = []
    for i in included_cols:
        name = col_names[i] if i < len(col_names) and col_names[i] else ""
        label = f"{i}: {name}" if name else str(i)
        headers.append(format_cell(label, truncate))

    rows: list[list[str]] = []
    for e in events:
        raw_row = e.get(row_key)
        if not raw_row:
            vals = [""] * n_cols
        else:
            vals = list(raw_row) + [""] * (n_cols - len(raw_row))
        rows.append([format_cell(vals[i], truncate) for i in included_cols])

    n_included = len(included_cols)
    col_widths = [
        max(3, len(headers[i]), *(len(r[i]) for r in rows))
        for i in range(n_included)
    ]

    def render_row(cells: list[str]) -> str:
        padded = [cells[i].ljust(col_widths[i]) for i in range(n_included)]
        return "| " + " | ".join(padded) + " |"

    sep = "| " + " | ".join("-" * col_widths[i] for i in range(n_included)) + " |"
    lines = [render_row(headers), sep, *(render_row(r) for r in rows)]
    return "\n".join(lines)
