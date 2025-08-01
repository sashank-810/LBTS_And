#!/bin/bash

# --- M2 DPO Preference Creation Script ---
echo "--- Starting Phase 1.2: Creating DPO Preference Dataset ---"

# This script runs once and processes all the data.
python scripts/math/create_dpo_prefs.py \
  --teacher_exp_dir "./outputs/M2_Llama3-8b_teacher" \
  --student_exp_dir "./outputs/M2_Llama3-8b_student" \
  --output_file "./dpo_math_data.jsonl"

echo "--- DPO Preference Dataset created at ./dpo_math_data.jsonl ---"