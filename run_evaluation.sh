#!/bin/bash

# --- Configuration ---
# This section should match the names and values used in all previous steps.
OUTPUT_DIR_BASE="./outputs"
TEACHER_EXP_NAME="Llama3-8b_teacher"
TEACHER_MODEL_NAME="llama-3-8b"
STUDENT_EXP_NAME="Llama3-8b_student"
STUDENT_MODEL_NAME="llama-3-8b"
NUM_RATIONALES_GENERATED=8

# --- THE FIX IS HERE ---
# We explicitly state that the exam was run only once.
NUM_REPETITIONS=1


# --- Script Logic ---
echo "--- Starting Final Evaluation: Aggregating LbT Scores ---"

# Execute the final evaluation script with all correct arguments
python scripts/math/search_rationale.py \
  --outputs "$OUTPUT_DIR_BASE" \
  --teacher_exp "$TEACHER_EXP_NAME" \
  --teacher_name "$TEACHER_MODEL_NAME" \
  --student_exp "$STUDENT_EXP_NAME" \
  --student_name "$STUDENT_MODEL_NAME" \
  --num_rationales $NUM_RATIONALES_GENERATED \
  --num_repetitions $NUM_REPETITIONS

echo "--- Evaluation Complete ---"