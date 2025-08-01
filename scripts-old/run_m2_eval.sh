#!/bin/bash

# --- M2 Final Evaluation Configuration ---
echo "--- Evaluating the fine-tuned M2 model: llama3-math-dpo-merged ---"

# The config file for our new model
EVAL_CONFIG="./examples/config/math/llama3-dpo-merged_eval.yaml"

# The test data to evaluate on (using the first split from M1)
EXAM_DATASET="./examples/datasets/math/math_splits/math200_r8s0"

# Where to save the output of this evaluation run
OUTPUT_PATH="./outputs/M2_Final_Evaluation"

# --- Script Logic ---
# Ensure the exam dataset exists
if [ ! -d "$EXAM_DATASET" ]; then
    echo "ERROR: Test dataset not found at $EXAM_DATASET."
    exit 1
fi

# Run the exam script
python scripts/exam.py \
  "$EVAL_CONFIG" \
  --output-path "$OUTPUT_PATH" \
  --exam-dataset-file "$EXAM_DATASET"

echo "--- Evaluation run complete. Now calculating accuracy... ---"

# The output of exam.py is a dataset. We need a simple script to get accuracy.
# We will use the search_rationale.py script in a clever way.
# Since we only generated one answer per problem, MAJ/MAX/SUM are all the same.
# This command will give us the direct greedy accuracy.
python scripts/math/search_rationale.py \
  --outputs "$OUTPUT_PATH" \
  --teacher_exp "" \
  --teacher_name "llama3-dpo-merged" \
  --student_exp "" \
  --student_name "llama3-dpo-merged" \
  --num_rationales 1 \
  --num_repetitions 1

echo "--- M2 Evaluation Finished ---"