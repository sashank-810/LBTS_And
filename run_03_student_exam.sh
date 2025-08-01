#!/bin/bash

echo "--- STEP 03: STUDENT EXAMINATION (LARGEST COMPUTE JOB) ---"
source config_m2.sh

TEACHER_EXP_NAME="${M2_EXPERIMENT_NAME}_teacher"
STUDENT_EXP_NAME="${M2_EXPERIMENT_NAME}_student"

# --- Part A: Prepare the teaching datasets ---
echo "Part A: Preparing teaching datasets..."
python scripts/math/prepare_teaching_dataset.py \
  --outputs "$BASE_OUTPUT_DIR" \
  --teacher_exp "$TEACHER_EXP_NAME" \
  --teacher_name "$TEACHER_MODEL_NAME" \
  --num_rationales $NUM_RATIONALES \
  --dataname "m2_train"
echo "Part A complete."

# --- Part B: Run the student exams ---
echo "Part B: Launching student exams. This will take a very long time."
NUM_SPLITS=$(($TOTAL_PROBLEMS / $PROBLEMS_PER_SPLIT))
if (( $TOTAL_PROBLEMS % $PROBLEMS_PER_SPLIT != 0 )); then
  NUM_SPLITS=$((NUM_SPLITS + 1))
fi

STUDENT_CONFIG="./examples/config/math/${STUDENT_MODEL_NAME}_exam.yaml"
STUDENT_EXP_DIR="${BASE_OUTPUT_DIR}/${STUDENT_EXP_NAME}"
DATA_PREFIX="m2_train_r${NUM_RATIONALES}s"

mkdir -p "${STUDENT_EXP_DIR}/${TEACHER_EXP_NAME}_exams"

for i in $(seq 0 $(($NUM_SPLITS - 1)))
do
  GPU_ID=$((i % NUM_GPUS))
  TEACHING_DATASET_PATH="${BASE_OUTPUT_DIR}/${TEACHER_EXP_NAME}/teaching/${DATA_PREFIX}${i}"
  OUTPUT_PATH="${STUDENT_EXP_DIR}/${TEACHER_EXP_NAME}_exams/${DATA_PREFIX}${i}"

  if [ ! -d "$TEACHING_DATASET_PATH" ]; then continue; fi

  echo "Launching Student Job: Split $i on GPU $GPU_ID"
  CUDA_VISIBLE_DEVICES=$GPU_ID python scripts/exam.py \
    "$STUDENT_CONFIG" \
    --output-path "$OUTPUT_PATH" \
    --teaching-dataset-file "$TEACHING_DATASET_PATH" \
    --exam-dataset-file "$SNAPSHOTS_PATH" &

  if (( ($i + 1) % $NUM_GPUS == 0 )); then wait; fi
done
wait
echo "--- STEP 03 COMPLETE. All LbT scores have been generated. ---"