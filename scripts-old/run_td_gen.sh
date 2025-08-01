#!/bin/bash

# --- Configuration ---
# The main directory where your outputs are stored
OUTPUT_DIR_BASE="./outputs"
# The name of the teacher experiment you just ran
TEACHER_EXP_NAME="Llama3-8b_teacher"
# A label for the teacher model. IMPORTANT: This must match the 'name' field in your config YAML
# In your llama-3-8b_trgen.yaml, it is likely 'llama-3-8b'
TEACHER_MODEL_NAME="llama-3-8b"
# The number of rationales you generated per problem in the previous step
NUM_RATIONALES_GENERATED=8

# --- Script Logic ---
echo "Starting preparation of the teaching dataset..."
echo "This will process all splits found in ${OUTPUT_DIR_BASE}/${TEACHER_EXP_NAME}/rationales/"

# Run the single command to process all splits at once.
# We explicitly provide the --num_rationales to match our data.
python scripts/math/prepare_teaching_dataset.py \
  --outputs "$OUTPUT_DIR_BASE" \
  --teacher_exp "$TEACHER_EXP_NAME" \
  --teacher_name "$TEACHER_MODEL_NAME" \
  --num_rationales $NUM_RATIONALES_GENERATED

echo "Teaching dataset preparation is complete!"
echo "Check for the new 'teaching' directory in ${OUTPUT_DIR_BASE}/${TEACHER_EXP_NAME}/"