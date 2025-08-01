#!/bin/bash

# --- Configuration ---
# The total number of splits you created (e.g., 0 to 9 is 10 splits)
NUM_SPLITS=10
# The number of GPUs you have available
NUM_GPUS=4

# --- Teacher and Student Model Configuration ---
# This should match the folder name from the previous steps
TEACHER_EXP_NAME="Llama3-8b_teacher"

# The name of the student model. This should match the prefix of your student config file
# e.g., 'llama-3-8b' will use 'llama-3-8b_exam.yaml'
STUDENT_MODEL_NAME="llama-3-8b"

# A new experiment name for this student run
STUDENT_EXP_NAME="Llama3-8b_student"


# --- Path Configuration ---
# The base directory where all outputs are stored
OUTPUT_DIR_BASE="./outputs"
# The prefix for your data split DIRECTORIES, must match what was generated
DATA_SPLIT_DIR_PREFIX="math200_r8s"
# Path to your student model's config file
STUDENT_CONFIG="./examples/config/math/${STUDENT_MODEL_NAME}_exam.yaml"
# Path to the general MATH snapshots which serve as the exam questions (EPs)
EXAM_DATASET_PATH="./examples/datasets/math/snapshots"


# --- Script Logic ---
echo "Starting student examination for $NUM_SPLITS splits across $NUM_GPUS GPUs..."

# Create the necessary base directory for the student's exam results
mkdir -p "$OUTPUT_DIR_BASE/$STUDENT_EXP_NAME/${TEACHER_EXP_NAME}_exams"

# Loop from 0 to 9 for your 10 splits
for i in $(seq 0 $(($NUM_SPLITS - 1)))
do
  # Assign a GPU ID (0, 1, 2, 3, 0, 1, ...)
  GPU_ID=$((i % NUM_GPUS))

  # --- Define Paths for this specific split ---
  SPLIT_NAME="${DATA_SPLIT_DIR_PREFIX}${i}"
  # Path to the teaching material for the student (input)
  TEACHING_DATASET_PATH="${OUTPUT_DIR_BASE}/${TEACHER_EXP_NAME}/teaching/${SPLIT_NAME}"
  # Path where the results of this exam will be saved (output)
  OUTPUT_PATH="${OUTPUT_DIR_BASE}/${STUDENT_EXP_NAME}/${TEACHER_EXP_NAME}_exams/${SPLIT_NAME}"

  # --- Sanity Checks before launching ---
  if [ ! -f "$STUDENT_CONFIG" ]; then
      echo "ERROR: Student config file not found at $STUDENT_CONFIG. Exiting."
      exit 1
  fi
  if [ ! -d "$TEACHING_DATASET_PATH" ]; then
      echo "ERROR: Formatted teaching data not found at $TEACHING_DATASET_PATH. Was the previous step successful? Skipping split $i."
      continue
  fi

  echo "Launching exam for split $i on GPU $GPU_ID..."

  # Run the exam.py script in the background on the assigned GPU
  CUDA_VISIBLE_DEVICES=$GPU_ID python scripts/exam.py \
    "$STUDENT_CONFIG" \
    --output-path "$OUTPUT_PATH" \
    --teaching-dataset-file "$TEACHING_DATASET_PATH" \
    --exam-dataset-file "$EXAM_DATASET_PATH" &

  # This is the "traffic controller" that waits for a batch of jobs to finish
  if (( ($(($i + 1)) % $NUM_GPUS == 0) )); then
    echo "Waiting for batch of student exams to finish..."
    wait
    echo "Batch finished. Launching next batch."
  fi
done

# Wait for the final batch of jobs (if NUM_SPLITS is not a multiple of NUM_GPUS)
echo "Waiting for the final student exams to complete..."
wait

echo "All student examination jobs are complete!"
echo "Results are saved in: ${OUTPUT_DIR_BASE}/${STUDENT_EXP_NAME}/${TEACHER_EXP_NAME}_exams/"