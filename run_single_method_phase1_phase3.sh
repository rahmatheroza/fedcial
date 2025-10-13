#!/bin/bash
# Script to run Phase 1 and Phase 3 for a single method
# Skips Phase 2 (5-fold CV) and validates model before personalization

# Activate conda environment (proper initialization)
source /opt/miniforge/etc/profile.d/conda.sh
conda activate env_fesvibs

# Use full Python path to ensure correct environment
PYTHON_BIN="/home/rh22708/.conda/envs/env_fesvibs/bin/python"

# Fix OpenCV GUI library issues
export QT_QPA_PLATFORM=offscreen
export MPLBACKEND=Agg

echo "======================================================================"
echo "Single Method Phase 1 + Phase 3 Experiment"
echo "======================================================================"
echo ""

# Configuration
METHOD_NAME="weighted_ce_weighted_sampling"
LOSS_TYPE="weighted_ce"
LOSS_PARAMS=""  # No extra params needed for weighted_ce
SAMPLING_STRATEGY="weighted"
BASE_DIR="/home/rh22708/m5/exp/single_method_test"
PHASE1_EPOCHS=1
PHASE3_EPOCHS=1
GPU_ID=0

mkdir -p "$BASE_DIR"

echo "Configuration:"
echo "  Method: $METHOD_NAME"
echo "  Loss Type: $LOSS_TYPE"
echo "  Sampling Strategy: $SAMPLING_STRATEGY"
echo "  Phase 1 Epochs: $PHASE1_EPOCHS"
echo "  Phase 3 Epochs: $PHASE3_EPOCHS"
echo "  GPU: $GPU_ID"
echo "  Base Directory: $BASE_DIR"
echo ""

# ============================================================================
# PHASE 1: Training with Model Saving
# ============================================================================

echo ""
echo "======================================================================"
echo "PHASE 1: TRAINING WITH MODEL SAVING"
echo "======================================================================"
echo ""

TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
PHASE1_DIR="$BASE_DIR/phase1_${METHOD_NAME}_${TIMESTAMP}"

CMD="$PYTHON_BIN FeSViBS_with_imbalance_handling.py \
    --dataset_name other \
    --num_clients 3 \
    --prop_type fedcial \
    --track_fairness_metrics True \
    --use_comprehensive_fairness True \
    --save_fairness_plots True \
    --fesvibs_arg True \
    --local_round 1 \
    --Epochs $PHASE1_EPOCHS \
    --lr 1e-4 \
    --batch_size 8 \
    --save_every_epochs 10 \
    --pretrained True \
    --root_dir /home/rh22708/data/ddi/images/ \
    --csv_file_path /home/rh22708/data/ddi/ddi_fold_0.csv \
    --save_dir $PHASE1_DIR \
    --loss_type $LOSS_TYPE \
    --sampling_strategy $SAMPLING_STRATEGY \
    --skip_model_saving False \
    --dev_id $GPU_ID"

if [ ! -z "$LOSS_PARAMS" ]; then
    CMD="$CMD $LOSS_PARAMS"
fi

echo "Phase 1 Command:"
echo "$CMD"
echo ""

# Run Phase 1
eval $CMD

if [ $? -ne 0 ]; then
    echo "❌ Phase 1 training failed!"
    exit 1
fi

echo ""
echo "✅ Phase 1 completed successfully!"
echo "Results saved to: $PHASE1_DIR"
echo ""

# Find the best model
BEST_MODEL_PATH="$PHASE1_DIR/best_model.pth"

if [ ! -f "$BEST_MODEL_PATH" ]; then
    echo "❌ Best model not found at: $BEST_MODEL_PATH"
    echo "Available model files:"
    find "$PHASE1_DIR" -name "*.pth" | head -10
    exit 1
fi

echo "✅ Found best model: $BEST_MODEL_PATH"

# Get model file size
MODEL_SIZE=$(du -h "$BEST_MODEL_PATH" | cut -f1)
echo "Model size: $MODEL_SIZE"

# Extract the best epoch from training logs
BEST_EPOCH=$(grep "NEW BEST FAIRNESS SCORE" "$PHASE1_DIR/training.log" | tail -1 | grep -oP 'Epoch \K[0-9]+')
if [ ! -z "$BEST_EPOCH" ]; then
    echo "Best model saved at epoch: $BEST_EPOCH"
else
    echo "Warning: Could not extract best epoch from logs"
fi

echo ""

# ============================================================================
# VALIDATION: Check loaded model performance
# ============================================================================

echo ""
echo "======================================================================"
echo "VALIDATION: CHECKING MODEL PERFORMANCE BEFORE PERSONALIZATION"
echo "======================================================================"
echo ""

cat > /tmp/validate_model.py << 'VALIDATION_SCRIPT'
#!/usr/bin/env python3
import sys
import os

# Add FeSViBS directory to Python path
sys.path.insert(0, '/home/rh22708/m5/FeSViBS')

import torch
import models
from dataset import other
import numpy as np
from torch.utils.data import DataLoader
from sklearn.metrics import balanced_accuracy_score
import argparse

def validate_model(model_path, csv_file, root_dir, device_id=0):
    """Validate the loaded model on the dataset"""
    
    device = f'cuda:{device_id}' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")
    
    # Load model
    print(f"Loading model from: {model_path}")
    checkpoint = torch.load(model_path, map_location=device, weights_only=False)
    
    # Extract train_chosen_blocks if available
    if isinstance(checkpoint, dict) and 'train_chosen_blocks' in checkpoint:
        train_chosen_blocks = checkpoint['train_chosen_blocks']
        print(f"Loaded train_chosen_blocks: {train_chosen_blocks}")
    else:
        # Fallback to default if not found in checkpoint
        train_chosen_blocks = [6, 2, 5, 4, 6, 3]
        print(f"Warning: train_chosen_blocks not found in checkpoint, using default: {train_chosen_blocks}")
    
    # Create network
    fesvibs_network = models.FeSVBiS(
        ViT_name='vit_base_r50_s16_224',
        num_classes=2,
        alpha=0,
        device=device,
        segmentation=False,
        prop_type='fedcial',
        num_clients=3,
        in_channels=3,
        ViT_pretrained=True,
        initial_block=1,
        final_block=6,
        resnet_dropout=None,
        DP=False,
        mean=0,
        std=0,
        dataset_name='other'
    ).to(device)
    
    # Load state dict
    if isinstance(checkpoint, dict):
        if 'model_state_dict' in checkpoint:
            fesvibs_network.load_state_dict(checkpoint['model_state_dict'])
        else:
            fesvibs_network.load_state_dict(checkpoint)
    else:
        fesvibs_network.load_state_dict(checkpoint.state_dict())
    
    print("✅ Model loaded successfully")
    
    # Load dataset
    print("Loading dataset...")
    _, test_dataloaders, _, _, _, _ = other(
        input_size=224,
        batch_size=8,
        root_dir=root_dir,
        csv_file_path=csv_file,
        num_workers=4,
        num_clients=3,
        noaugmentation=False
    )
    
    print(f"Dataset loaded: {len(test_dataloaders)} clients")
    
    # Evaluate on each client using the correct block selection
    fesvibs_network.eval()
    client_baccs = []
    
    # train_chosen_blocks already loaded from checkpoint above
    
    print("\n" + "="*60)
    print("VALIDATION RESULTS:")
    print("="*60)
    
    with torch.no_grad():
        for client_id in range(3):
            client_loader = test_dataloaders[client_id]
            chosen_block = train_chosen_blocks[client_id]
            
            print(f"Client {client_id} - Using block {chosen_block}")
            
            all_preds = []
            all_labels = []
            
            for batch_idx, (images, labels) in enumerate(client_loader):
                images = images.to(device)
                labels = labels.to(device)
                labels = labels.reshape(labels.shape[0])
                
                # Forward pass using the network's forward method with chosen block
                tail_output, aux_output_s, aux_output_t, y_new = fesvibs_network(
                    x=images, 
                    y=labels, 
                    chosen_block=chosen_block, 
                    client_idx=client_id
                )
                
                # Get predictions
                _, predicted = torch.max(tail_output, 1)
                
                all_preds.extend(predicted.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
            
            # Calculate balanced accuracy
            bacc = balanced_accuracy_score(all_labels, all_preds)
            client_baccs.append(bacc)
            
            print(f"Client {client_id} (Block {chosen_block}) - Balanced Accuracy: {bacc:.4f} ({bacc*100:.2f}%)")
    
    # Calculate overall metrics
    overall_bacc = np.mean(client_baccs)
    worst_bacc = np.min(client_baccs)
    best_bacc = np.max(client_baccs)
    fairness_gap = best_bacc - worst_bacc
    fairness_score = worst_bacc - 0.5 * fairness_gap
    
    print("\n" + "-"*60)
    print("SUMMARY:")
    print("-"*60)
    print(f"Overall Balanced Accuracy: {overall_bacc:.4f} ({overall_bacc*100:.2f}%)")
    print(f"Worst-Group Balanced Accuracy: {worst_bacc:.4f} ({worst_bacc*100:.2f}%)")
    print(f"Fairness Gap: {fairness_gap:.4f} ({fairness_gap*100:.2f}%)")
    print(f"Fairness Score: {fairness_score:.4f} ({fairness_score*100:.2f}%)")
    print("="*60)
    print("")
    
    return {
        'client_baccs': client_baccs,
        'overall_bacc': overall_bacc,
        'worst_bacc': worst_bacc,
        'fairness_gap': fairness_gap,
        'fairness_score': fairness_score
    }

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_path', type=str, required=True)
    parser.add_argument('--csv_file', type=str, required=True)
    parser.add_argument('--root_dir', type=str, required=True)
    parser.add_argument('--dev_id', type=int, default=0)
    args = parser.parse_args()
    
    validate_model(args.model_path, args.csv_file, args.root_dir, args.dev_id)
VALIDATION_SCRIPT

$PYTHON_BIN /tmp/validate_model.py \
    --model_path "$BEST_MODEL_PATH" \
    --csv_file /home/rh22708/data/ddi/ddi_fold_0.csv \
    --root_dir /home/rh22708/data/ddi/images/ \
    --dev_id $GPU_ID

if [ $? -ne 0 ]; then
    echo "❌ Model validation failed!"
    exit 1
fi

echo ""
echo "✅ Model validation completed!"
echo ""

# ============================================================================
# PHASE 3: POST-PROCESSING PERSONALIZATION
# ============================================================================

echo ""
echo "======================================================================"
echo "PHASE 3: POST-PROCESSING PERSONALIZATION"
echo "======================================================================"
echo ""

TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
PHASE3_DIR="$BASE_DIR/phase3_${METHOD_NAME}_personalized_${TIMESTAMP}"
mkdir -p "$PHASE3_DIR"

echo "Running personalization..."
echo "  Input model: $BEST_MODEL_PATH"
echo "  Output dir: $PHASE3_DIR"
echo "  Personalization epochs: $PHASE3_EPOCHS"
echo ""

$PYTHON_BIN post_processing_personalization.py \
    --global_model_path "$BEST_MODEL_PATH" \
    --save_dir "$PHASE3_DIR" \
    --dataset_name other \
    --num_clients 3 \
    --num_classes 2 \
    --input_size 224 \
    --batch_size 8 \
    --root_dir /home/rh22708/data/ddi/images/ \
    --csv_file_path /home/rh22708/data/ddi/ddi_fold_0.csv \
    --num_workers 8 \
    --model_name vit_base_r50_s16_224 \
    --pretrained True \
    --personalization_epochs $PHASE3_EPOCHS \
    --personalization_lr 1e-5 \
    --freeze_backbone True \
    --dev_id $GPU_ID

if [ $? -ne 0 ]; then
    echo "❌ Phase 3 personalization failed!"
    exit 1
fi

echo ""
echo "✅ Phase 3 personalization completed!"
echo "Results saved to: $PHASE3_DIR"
echo ""

# ============================================================================
# SUMMARY
# ============================================================================

echo ""
echo "======================================================================"
echo "EXPERIMENT SUMMARY"
echo "======================================================================"
echo ""
echo "Method: $METHOD_NAME"
echo "Phase 1 Results: $PHASE1_DIR"
echo "Phase 3 Results: $PHASE3_DIR"
echo ""
echo "Key files:"
echo "  Best model: $BEST_MODEL_PATH"
echo "  Phase 1 logs: $PHASE1_DIR/training.log"
echo "  Phase 3 logs: $PHASE3_DIR/personalization.log"
echo ""
echo "✅ ALL PHASES COMPLETED SUCCESSFULLY!"
echo ""

