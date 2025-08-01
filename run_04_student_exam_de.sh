#!/bin/bash

echo "--- PHASE 2, STEP 04: STUDENT EXAMINATION (SIMILARITY-BASED) ---"

# Load the master configuration for the DE experiment
source config_de.sh

# --- Calculate the number of splits to process ---
TRAIN_SET_SIZE=1218
NUM_SPLITS=$(( ($TRAIN_SET_SIZE + $PROBLEMS_PER_SPLIT - 1) / $PROBLEMS_PER_SPLIT ))
echo "Processing student exams for $NUM_SPLITS splits..."

# --- Define Paths and Configs ---
# This is the config for running student exams with our new Similarity Maker
STUDENT_CONFIG="./examples/config/de/llama-3-8b_exam.yaml"
TEACHER_EXP_DIR="${BASE_OUTPUT_DIR}/${DE_EXPERIMENT_NAME}_teacher"
STUDENT_EXP_DIR="${BASE_OUTPUT_DIR}/${DE_EXPERIMENT_NAME}_student"
DATA_PREFIX="de_train_aug_r${NUM_RATIONALES}s"

# The exam bank is the library of questions for the ExamMaker to search through
EXAM_BANK_PATH="./examples/datasets/de/de_exam_bank" 

# Create the output directory for the student exam results
mkdir -p "${STUDENT_EXP_DIR}/${DE_EXPERIMENT_NAME}_teacher_exams"

# --- Main Loop ---
# This will loop from 0 to 60 for our 61 splits
for i in $(seq 0 $(($NUM_SPLITS - 1)))
do
  # Assign a GPU ID
  GPU_ID=$((i % NUM_GPUS))
  
  # --- Define paths for this specific job ---
  # The input "teaching material" comes from the teacher's output for this split
  TEACHING_DATASET_PATH="${TEACHER_EXP_DIR}/rationales/${DATA_PREFIX}${i}"
  # The output will be saved in a corresponding new folder
  OUTPUT_PATH="${STUDENT_EXP_DIR}/${DE_EXPERIMENT_NAME}_teacher_exams/${DATA_PREFIX}${i}"
  
  # Check if the source data exists before launching
  if [ ! -d "$TEACHING_DATASET_PATH" ]; then
      echo "WARNING: Teaching data not found at $TEACHING_DATASET_PATH. Skipping split $i."
      continue
  fi

  echo "Launching Student Exam Job for DE Split $i on GPU $GPU_ID"
  
  # Run the exam.py engine in the background on the assigned GPU
  # This is the most important command.
  CUDA_VISIBLE_DEVICES=$GPU_ID python scripts/exam.py \
    "$STUDENT_CONFIG" \
    --output-path "$OUTPUT_PATH" \
    --teaching-dataset-file "$TEACHING_DATASET_PATH" \
    --exam-dataset-file "$EXAM_BANK_PATH" & # <-- This provides the full library for similarity search

  # Traffic controller for the GPUs
  if (( ($i + 1) % $NUM_GPUS == 0 )); then
    echo "Waiting for batch of jobs to finish..."
    wait
    echo "Batch finished. Launching next batch."
  fi
done

# Wait for any final running jobs
wait
echo "--- STEP 04 COMPLETE. All DE LbT scores have been generated. ---"