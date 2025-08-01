#!/bin/bash

echo "--- STEP 04 & 05: DPO PREFERENCE CREATION AND TRAINING ---"
source config_m2.sh

# --- Part A: Create the Preference Dataset ---
echo "Part A: Creating the DPO preference dataset..."
python scripts/math/create_dpo_prefs.py \
    --teacher_exp_dir "${BASE_OUTPUT_DIR}/${M2_EXPERIMENT_NAME}_teacher" \
    --student_exp_dir "${BASE_OUTPUT_DIR}/${M2_EXPERIMENT_NAME}_student" \
    --original_data_dir "$MATH_SPLITS_DIR" \
    --dataname_prefix "m2_train_r${NUM_RATIONALES}s" \
    --num_rationales $NUM_RATIONALES \
    --teacher_name "$TEACHER_MODEL_NAME" \
    --student_name "$STUDENT_MODEL_NAME" \
    --output_file "./dpo_math_data_full.jsonl"
echo "Part A complete. Full preference set created at ./dpo_math_data_full.jsonl"


# --- Part B: Run the DPO Training Pipeline ---
# This assumes you are inside the DPO repo directory or have it in your python path
# And that you have your train.py, prep.py, merge.py scripts ready
echo "Part B: Starting DPO fine-tuning process..."

# 1. Prepare and split the dataset
python dpo_prep.py # Assuming your prep script is named this and configured

# 2. Run the main training
# Note: DPO training is best done on a single, powerful GPU.
CUDA_VISIBLE_DEVICES=0,1,2,3 python dpo_train.py # Assuming your train script is configured

# 3. Merge the LoRA adapters
python dpo_merge.py # Assuming your merge script is configured

echo "--- STEP 04 & 05 COMPLETE. A new fine-tuned model has been created. ---"