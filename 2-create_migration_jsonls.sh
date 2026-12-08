#!/usr/bin/bash

source venv/bin/activate

RESULT_DIR="outputs/json/migration_records_parish_jsonls"

echo "Combining events with metadata"
./extracting-migrations-all_migrations_with_metadata.py \
    --books "outputs/csv/migration-data-table_fix/" \
    --year-predictions "outputs/csv/year_predictions_extended.csv" \
    --books-metadata "outputs/csv/migration_books_metadata.csv" \
    --output-dir "$RESULT_DIR/0-with-metadata"

echo "Filling columns"
./fill_column_values.py \
    --input-dir "$RESULT_DIR/0-with-metadata" \
    --output-dir "$RESULT_DIR/1-with-filled-columns"

echo "$RESULTS_DIR/1-with-filled-columns ready for column labeling."
echo "When done, add column labels to $RESULT_DIR/labeled_columns"