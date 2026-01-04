#!/bin/bash

# ==============================================================================
# Example Commands for the Prostate Multimodal Project
# ==============================================================================

# Activate your virtual environment if you haven't already
# source .venv/bin/activate

# --- Unimodal Training ---

# Train an MRI-only model
echo "Running MRI unimodal training..."
python -m src.prostate_multimodal.train.train_unimodal modality=mri \
    max_epochs=50 \
    learning_rate=1e-4 \
    batch_size=4

# Train a WSI-only model
echo "Running WSI unimodal training..."
python -m src.prostate_multimodal.train.train_unimodal modality=wsi \
    max_epochs=20 \
    learning_rate=1e-4 \
    batch_size=1 # MIL typically uses a batch size of 1 (one bag per batch)

# --- Multimodal Training ---

# Train a multimodal model with early fusion
echo "Running multimodal training with early fusion..."
python -m src.prostate_multimodal.train.train_multimodal fusion=early \
    max_epochs=50 \
    learning_rate=1e-4 \
    batch_size=4

# Train a multimodal model with intermediate (gated) fusion
echo "Running multimodal training with intermediate fusion..."
python -m src.prostate_multimodal.train.train_multimodal fusion=intermediate \
    max_epochs=50 \
    learning_rate=1e-4 \
    batch_size=4

# Train a multimodal model with late fusion
echo "Running multimodal training with late fusion..."
python -m src.prostate_multimodal.train.train_multimodal fusion=late \
    max_epochs=50 \
    learning_rate=1e-4 \
    batch_size=4

# --- Evaluation ---

# Evaluate a trained model on the test set
echo "Running evaluation..."
# Replace with the actual path to your trained model checkpoint
CHECKPOINT_PATH="path/to/your/model.ckpt"
if [ -f "$CHECKPOINT_PATH" ]; then
    python -m src.prostate_multimodal.eval.evaluate checkpoint_path=$CHECKPOINT_PATH
else
    echo "Checkpoint not found. Skipping evaluation. Please update the path in this script."
fi

echo "All example commands have been run."
