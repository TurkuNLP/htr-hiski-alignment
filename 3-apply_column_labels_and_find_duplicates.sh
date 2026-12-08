#!/usr/bin/bash

source venv/bin/activate

RESULT_DIR="outputs/json/migration_records_parish_jsonls"

echo "Applying column labels"
./apply_column_labels.py \
    --input-dir "$RESULT_DIR/1-with-filled-columns" \
    --output-dir "$RESULT_DIR/2-with-labeled-columns" \
    --labels "$RESULT_DIR/labeled_columns"

echo "Finding duplicates"
./extracting-migrations-overlap_discovery.py \
    --input-dir "$RESULT_DIR/2-with-labeled-columns" \
    --output-dir "$RESULT_DIR/3-with-duplicate-info" \
    --scorer "ratio" \
    --scorer-threshold 75 \
    --max-year-difference 5 \
    --min-info-count 2 \
    --allow-invalid-years \
    --allow-unknown-directions