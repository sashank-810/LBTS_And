#!/bin/bash

echo "--- PHASE 2, STEP 01: PREPARING DIFFERENTIAL EQUATIONS DATASET ---"


source config_de.sh

# This is the command to execute your new Python script
python scripts/de/prepare_de_datasets_aug.py \
    --raw_data_path "${DE_DATA_DIR}/${DE_RAW_DATA_FILE}" \
    --output_dir "$DE_DATA_DIR" \
    --num_tps_to_use $TOTAL_TPs_TO_USE \
    --num_eps_per_tp $NUM_EPs_PER_TP \
    --num_rationales $NUM_RATIONALES \
    --num_problems_per_split $PROBLEMS_PER_SPLIT

echo "--- STEP 01 COMPLETE. DE dataset should now be structured and split. ---"