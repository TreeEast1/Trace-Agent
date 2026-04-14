#!/bin/bash

# TRACE-Agent Training Script with RTX 5090 and Screen Support

CONDA_ENV="xai"
PYTHON="/home/user/miniconda3/envs/${CONDA_ENV}/bin/python"
PROJECT_DIR="/mnt/d/All_Project/cjl/TRACE-Agent"

echo "Starting TRACE-Agent training with RTX 5090..."
echo "Using conda env: ${CONDA_ENV}"

# Check if screen is available
if ! command -v screen &> /dev/null; then
    echo "Screen not found. Installing screen..."
    sudo apt-get update && sudo apt-get install -y screen
fi

# Check GPU
nvidia-smi

# Create screen session for training
screen -dmS trace_training bash -c "
    cd ${PROJECT_DIR}
    export CUDA_VISIBLE_DEVICES=0
    ${PYTHON} -m pip install -r requirements.txt
    ${PYTHON} src/train.py 2>&1 | tee logs/train_\$(date +%Y%m%d_%H%M%S).log
    echo 'Training completed. Press any key to exit.'
    read
"

echo "Training started in screen session 'trace_training'"
echo "Use 'screen -r trace_training' to attach to the session"
echo "Use 'screen -list' to see all sessions"