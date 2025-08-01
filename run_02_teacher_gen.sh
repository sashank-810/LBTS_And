#!/bin/bash

echo "--- STEP 02: GENERATING TEACHER RATIONALES (FULL SCALE) ---"
source config_m2.sh

# Calculate the number of splits that were created
NUM_SPLITS=$(($TOTAL_PROBLEMS / $PROBLEMS_PER_SPLIT))
if (( $TOTAL_PROBLEMS % $PROBLEMS_PER_SPLIT != 0 )); then
  NUM_SPLITS=$((NUM_SPLITS + 1))
fi
echo "Expecting $NUM_SPLITS splits to process..."

TEACHER_CONFIG="./examples/config/math/${TEACHER_MODEL_NAME}_trgen.yaml"
TEACHER_EXP_DIR="${BASE_OUTPUT_DIR}/${M2_EXPERIMENT_NAME}_teacher"
DATA_PREFIX="m2_train_r${NUM_RATIONALES}s"

mkdir -p "$TEACHER_EXP_DIR/rationales"

for i in $(seq 0 $(($NUM_SPLITS - 1)))
do
  GPU_ID=$((i % NUM_GPUS))
  EXAM_DATASET_DIR="${MATH_SPLITS_DIR}/${DATA_PREFIX}${i}"
  OUTPUT_PATH="${TEACHER_EXP_DIR}/rationales/${DATA_PREFIX}${i}"
  
  if [ ! -d "$EXAM_DATASET_DIR" ]; then continue; fi

  echo "Launching Teacher Job: Split $i on GPU $GPU_ID"
  CUDA_VISIBLE_DEVICES=$GPU_ID python scripts/exam.py \
    $TEACHER_CONFIG \
    --output-path "$OUTPUT_PATH" \
    --exam-dataset-file "$EXAM_DATASET_DIR" &

  if (( ($i + 1) % $NUM_GPUS == 0 )); then wait; fi
done
wait
echo "--- STEP 02 COMPLETE. All teacher rationales generated. ---"