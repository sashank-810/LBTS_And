#!/bin/bash

# --- M2 Teacher Gen Configuration ---
NUM_SPLITS=5  # We created 5 splits (50 problems / 10 per split)
AVAILABLE_GPUS=(1 2 3)
NUM_GPUS=${#AVAILABLE_GPUS[@]}
TEACHER_CONFIG="./examples/config/math/llama-3-8b_trgen.yaml"
OUTPUT_DIR_BASE="./outputs"
TEACHER_EXP_NAME="M2_Llama3-8b_teacher" # New experiment name for M2
DATA_SPLIT_DIR_PREFIX="m2_train_r32s"  # New data prefix


# --- Script Logic ---
echo "Starting M2 teacher generation for $NUM_SPLITS splits..."
mkdir -p "$OUTPUT_DIR_BASE/$TEACHER_EXP_NAME/rationales"

for i in $(seq 0 $(($NUM_SPLITS - 1)))
do
  # Assign a GPU from the available list
  GPU_INDEX=$((i % NUM_GPUS))
  GPU_ID=${AVAILABLE_GPUS[$GPU_INDEX]}
  EXAM_DATASET_DIR="./examples/datasets/math/math_splits/${DATA_SPLIT_DIR_PREFIX}${i}"
  OUTPUT_PATH="${OUTPUT_DIR_BASE}/${TEACHER_EXP_NAME}/rationales/${DATA_SPLIT_DIR_PREFIX}${i}"

  if [ ! -d "$EXAM_DATASET_DIR" ]; then
      echo "ERROR: Data directory not found at $EXAM_DATASET_DIR. Skipping split $i."
      continue
  fi

  echo "Launching M2 teacher job for split $i on GPU $GPU_ID..."
  
  CUDA_VISIBLE_DEVICES=$GPU_ID python scripts/exam.py \
    $TEACHER_CONFIG \
    --output-path "$OUTPUT_PATH" \
    --exam-dataset-file "$EXAM_DATASET_DIR" &

  # Traffic controller: Wait for a batch of jobs to finish before launching more.
  if (( ($(($i + 1)) % $NUM_GPUS == 0) )); then
    echo "Waiting for batch of jobs (on GPUs ${AVAILABLE_GPUS[*]}) to finish..."
    wait
    echo "Batch finished. Launching next batch."
  fi
done

# Wait for any remaining jobs to finish
wait
echo "All M2 teacher generation jobs are complete!"