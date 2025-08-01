#!/bin/bash

# --- Configuration ---
# The total number of splits you have (0 to 9 means 10 splits)
NUM_SPLITS=10
# The number of GPUs you have available
NUM_GPUS=4
# Path to your teacher model's config file
TEACHER_CONFIG="./examples/config/math/llama-3-8b_trgen.yaml"
# Main output directory
OUTPUT_DIR_BASE="./outputs"
# A name for this specific teacher experiment
TEACHER_EXP_NAME="Llama3-8b_teacher"
# The prefix for your data split DIRECTORIES
DATA_SPLIT_DIR_PREFIX="math200_r8s"


# --- Script Logic ---
echo "Starting teacher generation for $NUM_SPLITS splits across $NUM_GPUS GPUs..."

# Create necessary directories
mkdir -p "$OUTPUT_DIR_BASE/$TEACHER_EXP_NAME/rationales"

# Loop from 0 to 9 (for your 10 splits)
for i in $(seq 0 $(($NUM_SPLITS - 1)))
do
  # Assign a GPU ID based on the loop index (0, 1, 2, 3, 0, 1, 2, 3, ...)
  GPU_ID=$((i % NUM_GPUS))

  # --- CORRECTED PATH LOGIC ---
  # Define the path to the input dataset DIRECTORY and the output path
  EXAM_DATASET_DIR="./examples/datasets/math/math_splits/${DATA_SPLIT_DIR_PREFIX}${i}"
  OUTPUT_PATH="${OUTPUT_DIR_BASE}/${TEACHER_EXP_NAME}/rationales/${DATA_SPLIT_DIR_PREFIX}${i}"

  # Check if the data DIRECTORY actually exists before launching the job
  if [ ! -d "$EXAM_DATASET_DIR" ]; then
      echo "ERROR: Data directory not found at $EXAM_DATASET_DIR. Skipping split $i."
      continue
  fi

  echo "Launching job for split $i on GPU $GPU_ID, using data from $EXAM_DATASET_DIR"

  # Run the command in the background, assigned to a specific GPU
  # We pass the DIRECTORY to --exam-dataset-file
  CUDA_VISIBLE_DEVICES=$GPU_ID python scripts/exam.py \
    $TEACHER_CONFIG \
    --output-path "$OUTPUT_PATH" \
    --exam-dataset-file "$EXAM_DATASET_DIR" &

  # This line is the traffic controller.
  # If we have launched a full batch of jobs (equal to NUM_GPUS), wait for them to finish.
  if (( ($(($i + 1)) % $NUM_GPUS == 0) )); then
    echo "Waiting for batch of jobs to finish..."
    wait
    echo "Batch finished. Launching next batch."
  fi
done

# Wait for the last batch of jobs to finish (if the total is not a multiple of NUM_GPUS)
echo "Waiting for the final jobs to complete..."
wait

echo "All teacher generation jobs are complete!"