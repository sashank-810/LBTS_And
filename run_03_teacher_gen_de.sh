#!/bin/bash

echo "--- PHASE 2, STEP 03: GENERATING TEACHER RATIONALES FOR DE ---"

# This loads all the variables from our central control panel
source config_de.sh

# --- Calculate the number of splits to process ---
# Based on the 1218 training problems and 20 problems per split from Step 1
TRAIN_SET_SIZE=1218 # This came from the output of the previous script
# Ceiling division to calculate number of splits correctly
NUM_SPLITS=$(( ($TRAIN_SET_SIZE + $PROBLEMS_PER_SPLIT - 1) / $PROBLEMS_PER_SPLIT ))
echo "Found $TRAIN_SET_SIZE training problems. Processing $NUM_SPLITS splits..."

# --- Define Paths and Configs ---
# This is the config for generating TRs (no teaching, just answering)
TEACHER_CONFIG="./examples/config/de/llama-3-8b_trgen.yaml" 
# This is the unique directory for this entire DE experiment
TEACHER_EXP_DIR="${BASE_OUTPUT_DIR}/${DE_EXPERIMENT_NAME}_teacher"
# This is the directory containing the augmented data splits
DE_SPLITS_DIR="./examples/datasets/de/de_splits_augmented"
# The prefix for the split files we created
DATA_PREFIX="de_train_aug_r${NUM_RATIONALES}s"

# Create the output directory for the rationales
mkdir -p "$TEACHER_EXP_DIR/rationales"

# --- Main Loop ---
# This will loop from 0 to 60 for our 61 splits
for i in $(seq 0 $(($NUM_SPLITS - 1)))
do
  # Assign a GPU ID (0, 1, 2, 3, 0, 1, 2, ...)
  GPU_ID=$((i % NUM_GPUS))
  
  # Define paths for this specific job
  # The input is one of the split files we created in Step 1
  EXAM_DATASET_DIR="${DE_SPLITS_DIR}/${DATA_PREFIX}${i}"
  # The output will be saved in a corresponding new folder
  OUTPUT_PATH="${TEACHER_EXP_DIR}/rationales/${DATA_PREFIX}${i}"
  
  # Check if the source data exists before launching the job
  if [ ! -d "$EXAM_DATASET_DIR" ]; then
      echo "WARNING: Data directory not found at $EXAM_DATASET_DIR. Skipping split $i."
      continue
  fi

  echo "Launching Teacher Job for DE Split $i on GPU $GPU_ID"
  
  # Run the exam.py engine in the background on the assigned GPU
  # It is in "no demo" mode, so it only solves the problems in the exam file
  CUDA_VISIBLE_DEVICES=$GPU_ID python scripts/exam.py \
    $TEACHER_CONFIG \
    --output-path "$OUTPUT_PATH" \
    --exam-dataset-file "$EXAM_DATASET_DIR" &

  # This is the traffic controller. It waits for a batch of jobs to finish before starting the next.
  if (( ($i + 1) % $NUM_GPUS == 0 )); then
    echo "Waiting for batch of jobs to finish..."
    wait
    echo "Batch finished. Launching next batch."
  fi
done

# Wait for any final running jobs to complete
wait
echo "--- STEP 03 COMPLETE. All DE teacher rationales have been generated. ---"