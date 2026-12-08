# %%
from collections import Counter, defaultdict
import csv
from pathlib import Path
from natsort import natsorted
import matplotlib.pyplot as plt
import seaborn as sns

import orjson as json
from tqdm import tqdm

INPUT_DIR = Path(
    "outputs/json/migration_records_parish_jsonls/3-with-duplicate-info"
)
OUTPUT_CSV = Path("outputs/csv/duplicate_book_ratios.csv")
MIN_RATIO = 0.25

# %% [markdown]
# ## Count unique pages per book and duplicate pages per reference book.

# %%
book_total_pages: Counter[str] = Counter()
book_dup_counts: dict[str, Counter[str]] = defaultdict(Counter)

jsonl_files = sorted(INPUT_DIR.glob("*.jsonl"))
for jsonl_path in tqdm(jsonl_files, desc="Scanning parishes"):
    seen_pages: set[tuple[str, int, str]] = set()
    with open(jsonl_path, "rb") as fp:
        for line in fp:
            event = json.loads(line)
            book = event["book"]
            page_key = (book, event["page_n"], event["side"])
            if page_key in seen_pages:
                continue
            seen_pages.add(page_key)
            book_total_pages[book] += 1

            duplicate_of = event.get("duplicate_of")
            if event.get("duplicate") and duplicate_of:
                ref_book = duplicate_of[0]["book"]
                book_dup_counts[book][ref_book] += 1

# %% [markdown]
# ## Get duplicate data

# %%

rows = []
rows_over_threshold = []
for book, ref_counts in book_dup_counts.items():
    total_pages = book_total_pages[book]
    for ref_book, dup_pages in ref_counts.items():
        ratio = dup_pages / total_pages
        ratio_display = round(ratio * 100, 2)
        row = (book, ref_book, ratio_display)
        rows.append(row)
        if ratio > MIN_RATIO:
            rows_over_threshold.append(row)

rows_over_threshold = natsorted(rows_over_threshold, key=lambda row: row[0])

# %% [markdown]
# ## Distribution of duplicate ratios

# %%
ax = sns.kdeplot([row[2] for row in rows])
ax.set_xlabel("Duplicate ratio (%)")

# %% [markdown]
# ## Export

# %%

OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
with open(OUTPUT_CSV, "w", newline="", encoding="utf-8") as fp:
    writer = csv.writer(fp)
    writer.writerow(["book", "duplicate_of", "ratio %"])
    writer.writerows(rows_over_threshold)

print(
    f"Wrote {len(rows_over_threshold)} duplicate book relations "
    f"(>{MIN_RATIO * 100}%) to {OUTPUT_CSV}"
)
