#!/bin/bash

# --- M2 Prepare Teaching Data Configuration ---
OUTPUT_DIR_BASE="./outputs"
TEACHER_EXP_NAME="M2_Llama3-8b_teacher"
TEACHER_MODEL_NAME="llama-3-8b"
NUM_RATIONALES_GENERATED=32

echo "--- Preparing M2 teaching dataset for student exams ---"

# This script needs to know the correct data prefix to find the source files
python scripts/math/prepare_teaching_dataset.py \
  --outputs "$OUTPUT_DIR_BASE" \
  --teacher_exp "$TEACHER_EXP_NAME" \
  --teacher_name "$TEACHER_MODEL_NAME" \
  --num_rationales $NUM_RATIONALES_GENERATED \
  --dataname "m2_train"

echo "--- M2 teaching dataset preparation complete. ---"