# In config_de.sh

#!/bin/bash

# --- Core DE Experiment Hyperparameters ---
export TOTAL_TPs_TO_USE=400 # Number of Teaching Problems to process
export NUM_EPs_PER_TP=3     # Number of Exam Problems per TP
export NUM_RATIONALES=32    # TR-TA pairs to generate for each TP
export PROBLEMS_PER_SPLIT=20 # This will create 400/20 = 20 splits for the training set.

# --- Model & Experiment Configuration ---
export TEACHER_MODEL_NAME="llama-3-8b"
export STUDENT_MODEL_NAME="llama-3-8b"
export DE_EXPERIMENT_NAME="DE_M2_Llama3-8b" # A unique name for this run

# --- Hardware Configuration ---
export NUM_GPUS=4

# --- DPO Training Configuration ---
export DPO_EPOCHS=1 # Start with 1 epoch to avoid overfitting, as we learned.
export DPO_LEARNING_RATE=2e-5

# --- Path Configuration ---
# All new data will go into a dedicated 'de' subdirectory
export DE_DATA_DIR="./examples/datasets/de"
export DE_RAW_DATA_FILE="raw_diff_eq.json" 
export BASE_OUTPUT_DIR="./outputs"