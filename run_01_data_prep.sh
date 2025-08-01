#!/bin/bash

echo "--- STEP 01: PREPARING FULL M2 TRAINING DATASET ---"

# Load the master configuration
source config_m2.sh

# Calculate the actual number of problems to use (can be all 1564 or a subset)
# Note: The prepare script will find all problems with snapshots up to this limit.
NUM_TO_PROCESS=$TOTAL_PROBLEMS

# Run the data preparation script
python scripts/math/prepare_m2_datasets.py \
  --num_total_problems $NUM_TO_PROCESS \
  --num_rationales $NUM_RATIONALES \
  --num_problems $PROBLEMS_PER_SPLIT

echo "--- STEP 01 COMPLETE. Dataset splits created. ---"