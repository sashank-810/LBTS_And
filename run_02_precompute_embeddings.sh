#!/bin/bash
echo "--- PIPELINE STEP 2: PRE-COMPUTING EMBEDDINGS ---"
source config_de.sh

python scripts/de/precompute_embeddings.py \
    --exam_bank_path "${DE_DATA_DIR}/de_exam_bank" \
    --output_path "${DE_DATA_DIR}/de_exam_bank_embeddings.pt"

echo "--- STEP 2 COMPLETE. ---"