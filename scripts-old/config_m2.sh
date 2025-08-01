# In config_m2.sh

#!/bin/bash

# --- Core M2 Hyperparameters ---
export TOTAL_PROBLEMS=1564
export NUM_RATIONALES=32
export PROBLEMS_PER_SPLIT=20 # This will create ~79 splits. A good balance for manageability.

# --- Model & Experiment Configuration ---
export TEACHER_MODEL_NAME="llama-3-8b"
export STUDENT_MODEL_NAME="llama-3-8b"
export M2_EXPERIMENT_NAME="M2_FULL_Llama3-8b" # A name for this entire run

# --- Hardware Configuration ---
export NUM_GPUS=4 # The number of GPUs to parallelize across

# --- DPO Training Configuration ---
export DPO_EPOCHS=1
export DPO_LEARNING_RATE=5e-5

# --- Path Configuration ---
# You generally won't need to change these
export BASE_OUTPUT_DIR="./outputs"
export MATH_SPLITS_DIR="./examples/datasets/math/math_splits"
export SNAPSHOTS_PATH="./examples/datasets/math/snapshots"