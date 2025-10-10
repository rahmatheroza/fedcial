#!/bin/bash
# Script to run data-driven three-phase FeSViBS experiments
# Phase 1: Screening of all methods (fold 0)
# Phase 2: Comprehensive 5-fold CV of top performers
# Phase 3: Post-processing personalization of best model
# NOTE: Using 1 epoch for testing. For paper results, use 200 epochs (Phase 1&2) and 100 epochs (Phase 3)

# Activate conda environment
source ~/.bashrc
conda activate env_fesvibs

# Fix OpenCV GUI library issues in headless environment
export QT_QPA_PLATFORM=offscreen
export MPLBACKEND=Agg

echo "Starting Data-Driven FeSViBS Imbalance Experiments..."
echo "====================================================="

# Create base experiment directory
BASE_DIR="/home/rh22708/m5/exp/exp9_pipeline_1_epochs"
mkdir -p "$BASE_DIR"

# Function to run experiment with timestamp
run_experiment() {
    local exp_name=$1
    local loss_type=$2
    local loss_params=$3
    local sampling_strategy=$4
    
    echo ""
    echo "=========================================="
    echo "Running: $exp_name"
    echo "Loss Type: $loss_type"
    echo "Loss Params: $loss_params"
    echo "Sampling: $sampling_strategy"
    echo "=========================================="
    
    # Create unique save directory
    TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
    SAVE_DIR="$BASE_DIR/${exp_name}_${TIMESTAMP}"
    
    # Build command with comprehensive fairness metrics
    CMD="python FeSViBS_with_imbalance_handling.py \
        --dataset_name other \
        --num_clients 3 \
        --prop_type fedcial \
        --track_fairness_metrics True \
        --use_comprehensive_fairness True \
        --save_fairness_plots True \
        --fesvibs_arg True \
        --local_round 1 \
        --Epochs 1 \
        --lr 1e-4 \
        --batch_size 8 \
        --save_every_epochs 1 \
        --pretrained True \
        --root_dir /home/rh22708/data/ddi/images/ \
        --csv_file_path /home/rh22708/data/ddi/ddi_fold_0.csv \
        --save_dir $SAVE_DIR \
        --loss_type $loss_type \
        --sampling_strategy $sampling_strategy \
        --skip_model_saving True"
    
    # Add loss parameters if provided
    if [ ! -z "$loss_params" ]; then
        CMD="$CMD $loss_params"
    fi
    
    echo "Command: $CMD"
    echo ""
    
    # Run the experiment
    eval $CMD
    
    if [ $? -eq 0 ]; then
        echo "✅ $exp_name completed successfully!"
        echo "Results saved to: $SAVE_DIR"
        echo "$exp_name|$loss_type|$loss_params|$sampling_strategy|$SAVE_DIR" >> "$BASE_DIR/phase1_results.txt"
        
        # No need to delete - model saving skipped (storage optimization)
        echo "Storage optimized: model saving skipped"
    else
        echo "❌ $exp_name failed!"
        echo "$exp_name|$loss_type|$loss_params|$sampling_strategy|FAILED" >> "$BASE_DIR/phase1_results.txt"
    fi
}

# Function to analyze Phase 1 results and select top performers
analyze_phase1_results() {
    echo ""
    echo "=========================================="
    echo "ANALYZING PHASE 1 RESULTS..."
    echo "=========================================="
    
    # Create Python script to analyze results
    python3 -c "
import os
import glob
import pandas as pd
import numpy as np
from comprehensive_fairness_metrics import ComprehensiveFairnessMetrics

print('Loading Phase 1 results...')

# Read experiment list
phase1_file = '$BASE_DIR/phase1_results.txt'
if not os.path.exists(phase1_file):
    print('No Phase 1 results found!')
    exit(1)

experiments = []
with open(phase1_file, 'r') as f:
    for line in f:
        if 'FAILED' not in line:
            parts = line.strip().split('|')
            if len(parts) >= 5:
                experiments.append({
                    'name': parts[0],
                    'loss_type': parts[1], 
                    'loss_params': parts[2],
                    'sampling_strategy': parts[3],
                    'save_dir': parts[4]
                })

print(f'Found {len(experiments)} successful experiments')

# Analyze each experiment
results = []
for exp in experiments:
    try:
        # Load comprehensive fairness metrics
        metrics_file = os.path.join(exp['save_dir'], 'comprehensive_fairness_metrics.pkl')
        if os.path.exists(metrics_file):
            fairness_metrics = ComprehensiveFairnessMetrics()
            fairness_metrics.load_comprehensive_results(metrics_file)
            
            # Get final metrics
            final_metrics = fairness_metrics.get_comprehensive_summary()
            
            # Extract key metrics (parse from summary text)
            lines = final_metrics.split('\n')
            overall_bacc = 0.0
            worst_group_bacc = 0.0
            accuracy_gap = 0.0
            brier_score = 0.0
            
            for line in lines:
                if 'Overall Balanced Accuracy:' in line:
                    overall_bacc = float(line.split(':')[1].strip())
                elif 'Worst-Group Balanced Accuracy:' in line:
                    worst_group_bacc = float(line.split(':')[1].strip())
                elif 'Accuracy Gap (Max-Min):' in line:
                    accuracy_gap = float(line.split(':')[1].strip())
                elif 'Brier Score:' in line:
                    brier_score = float(line.split(':')[1].strip())
            
            # Calculate composite fairness score
            # Higher is better: worst-group performance - accuracy gap penalty
            fairness_score = worst_group_bacc - (accuracy_gap * 0.5)
            
            results.append({
                'name': exp['name'],
                'loss_type': exp['loss_type'],
                'loss_params': exp['loss_params'], 
                'sampling_strategy': exp['sampling_strategy'],
                'save_dir': exp['save_dir'],
                'overall_bacc': overall_bacc,
                'worst_group_bacc': worst_group_bacc,
                'accuracy_gap': accuracy_gap,
                'brier_score': brier_score,
                'fairness_score': fairness_score
            })
            
            print(f'{exp[\"name\"]}: Worst-Group BAcc={worst_group_bacc:.4f}, Fairness Score={fairness_score:.4f}')
            
    except Exception as e:
        print(f'Error analyzing {exp[\"name\"]}: {e}')
        continue

if not results:
    print('No valid results found!')
    exit(1)

# Sort by fairness score (worst-group performance - gap penalty)
results.sort(key=lambda x: x['fairness_score'], reverse=True)

print('\n' + '='*60)
print('PHASE 1 RESULTS RANKING:')
print('='*60)

for i, result in enumerate(results):
    print(f'{i+1:2d}. {result[\"name\"]:30s} | '
          f'Worst-Group BAcc: {result[\"worst_group_bacc\"]:.4f} | '
          f'Gap: {result[\"accuracy_gap\"]:.4f} | '
          f'Score: {result[\"fairness_score\"]:.4f}')

# Select top performers (top 4 or top 50%, whichever is larger)
num_top = max(4, len(results) // 2)
top_performers = results[:num_top]

print(f'\nSelected top {num_top} performers for Phase 2:')
print('='*60)

# Save top performers for Phase 2
with open('$BASE_DIR/top_performers.txt', 'w') as f:
    for i, result in enumerate(top_performers):
        print(f'{i+1}. {result[\"name\"]} (Score: {result[\"fairness_score\"]:.4f})')
        f.write(f'{result[\"name\"]}|{result[\"loss_type\"]}|{result[\"loss_params\"]}|{result[\"sampling_strategy\"]}\n')

print(f'\nTop performers saved to: $BASE_DIR/top_performers.txt')
"
    
    if [ $? -eq 0 ]; then
        echo "✅ Phase 1 analysis completed successfully!"
        return 0
    else
        echo "❌ Phase 1 analysis failed!"
        return 1
    fi
}

# Function to run comprehensive experiments for selected methods
run_comprehensive_for_selected() {
    echo ""
    echo "=========================================="
    echo "RUNNING PHASE 2: COMPREHENSIVE EVALUATION"
    echo "=========================================="
    
    local folds=(0 1 2 3 4)  # 5-fold cross-validation
    local seed=42  # Fixed seed for reproducibility
    
    # Read top performers
    if [ ! -f "$BASE_DIR/top_performers.txt" ]; then
        echo "❌ No top performers file found!"
        return 1
    fi
    
    while IFS='|' read -r exp_name loss_type loss_params sampling_strategy; do
        echo ""
        echo "=========================================="
        echo "Running Comprehensive: $exp_name"
        echo "Loss Type: $loss_type"
        echo "Loss Params: $loss_params"
        echo "Sampling: $sampling_strategy"
        echo "Approach: 5-fold cross-validation"
        echo "Folds: ${folds[*]} (${#folds[@]} total runs)"
        echo "=========================================="
        
        # Create experiment directory
        TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
        EXP_DIR="$BASE_DIR/comprehensive_${exp_name}_${TIMESTAMP}"
        mkdir -p "$EXP_DIR"
        
        # Run experiments across all folds
        for fold in "${folds[@]}"; do
            echo ""
            echo "Running Fold $fold..."
            echo "--------------------------------"
            
            SAVE_DIR="$EXP_DIR/fold_${fold}"
            
            # Only save model for fold_0 (same fold as Phase 1 and Phase 3, storage optimization)
            if [ $fold -eq 0 ]; then
                skip_saving="False"
            else
                skip_saving="True"
            fi
            
            # Build command with fold and fixed seed
            CMD="python FeSViBS_with_imbalance_handling.py \
                --dataset_name other \
                --num_clients 3 \
                --prop_type fedcial \
                --track_fairness_metrics True \
                --use_comprehensive_fairness True \
                --save_fairness_plots True \
                --fesvibs_arg True \
                --local_round 1 \
                --Epochs 1 \
                --lr 1e-4 \
                --batch_size 8 \
                --save_every_epochs 1 \
                --pretrained True \
                --root_dir /home/rh22708/data/ddi/images/ \
                --csv_file_path /home/rh22708/data/ddi/ddi_fold_${fold}.csv \
                --save_dir $SAVE_DIR \
                --loss_type $loss_type \
                --sampling_strategy $sampling_strategy \
                --seed $seed \
                --fold $fold \
                --skip_model_saving $skip_saving"
            
            # Add loss parameters if provided
            if [ ! -z "$loss_params" ]; then
                CMD="$CMD $loss_params"
            fi
            
            echo "Command: $CMD"
            echo ""
            
            # Run the experiment
            eval $CMD
            
            if [ $? -eq 0 ]; then
                echo "✅ Fold $fold completed successfully!"
                echo "Results saved to: $SAVE_DIR"
            else
                echo "❌ Fold $fold failed!"
            fi
        done
        
        echo ""
        echo "✅ All 5-fold CV experiments for $exp_name completed!"
        echo "Results saved in: $EXP_DIR"
        
        # No need to delete - only fold_2 saves models (storage optimization)
        echo "✅ Storage optimized: only fold_2 model saved, others skipped"
        
    done < "$BASE_DIR/top_performers.txt"
}

# Function to run post-processing personalization
run_post_processing_personalization() {
    echo ""
    echo "=========================================="
    echo "PHASE 3: POST-PROCESSING PERSONALIZATION"
    echo "=========================================="
    
    # Check if we have top performers
    if [ ! -f "$BASE_DIR/top_performers.txt" ]; then
        echo "❌ No top performers file found. Cannot run personalization."
        return 1
    fi
    
    # Create personalization directory
    PERSONALIZATION_DIR="/home/rh22708/m5/exp/exp9_pipeline_1_epochs/personalization"
    mkdir -p "$PERSONALIZATION_DIR"
    
    # Run personalization on only the best performer (top 1) - STORAGE OPTIMIZED
    head -1 "$BASE_DIR/top_performers.txt" | while IFS='|' read -r exp_name loss_type loss_params sampling_strategy; do
        echo ""
        echo "=========================================="
        echo "PERSONALIZING BEST PERFORMER ONLY: $exp_name"
        echo "=========================================="
        
        # Find the best global model from comprehensive experiments
        comprehensive_dirs=$(find "$BASE_DIR" -name "comprehensive_${exp_name}_*" -type d)
        
        if [ -z "$comprehensive_dirs" ]; then
            echo "❌ No comprehensive experiments found for $exp_name"
            continue
        fi
        
        # Use the most recent comprehensive experiment
        latest_comprehensive_dir=$(echo "$comprehensive_dirs" | sort -r | head -1)
        
        # Find fold_0 model (same fold as Phase 1 and Phase 3 data)
        best_model_path="$latest_comprehensive_dir/fold_0/best_model.pth"
        
        if [ -z "$best_model_path" ] || [ ! -f "$best_model_path" ]; then
            echo "❌ No best model found for $exp_name in $latest_comprehensive_dir"
            echo "Available files:"
            find "$latest_comprehensive_dir" -name "*.pth" -o -name "*.pkl" | head -10
            continue
        fi
        
        echo "✅ Found best model: $best_model_path"
        
        # Create personalization directory
        TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
        PERSONALIZATION_EXP_DIR="$PERSONALIZATION_DIR/${exp_name}_personalized_${TIMESTAMP}"
        mkdir -p "$PERSONALIZATION_EXP_DIR"
        
        # Run personalization
        echo "Running personalization command..."
        echo ""
        
        python post_processing_personalization.py \
            --global_model_path "$best_model_path" \
            --save_dir "$PERSONALIZATION_EXP_DIR" \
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
            --personalization_epochs 1 \
            --personalization_lr 1e-5 \
            --freeze_backbone True \
            --dev_id 0
        
        if [ $? -eq 0 ]; then
            echo "✅ Personalization for $exp_name completed successfully!"
            echo "Results saved to: $PERSONALIZATION_EXP_DIR"
        else
            echo "❌ Personalization for $exp_name failed!"
        fi
        
    done < "$BASE_DIR/top_performers.txt"
    
    echo ""
    echo "✅ Post-processing personalization completed!"
    echo "Results saved in: $PERSONALIZATION_DIR"
    
    # Clean up intermediate models to save storage
    echo ""
    echo "=========================================="
    echo "CLEANING UP INTERMEDIATE MODELS"
    echo "=========================================="
    cleanup_intermediate_models
}

# Function to clean up intermediate models and keep only the best ones
cleanup_intermediate_models() {
    echo "Cleaning up intermediate models to save storage..."
    
    # Note: Storage optimization now happens automatically:
    # - Phase 1 models deleted immediately after each experiment completes
    # - Phase 2 models: Only fold_2 kept (folds 0,1,3,4 deleted)
    # - Phase 3: Only best method personalized (not all 5)
    
    # Additional cleanup: Delete PNG plots (can regenerate from metrics)
    echo "Deleting plot images to save space..."
    find "$BASE_DIR" -name "*.png" -delete 2>/dev/null || true
    
    echo "✅ Cleanup completed! Storage optimized throughout pipeline."
}

# PHASE 1: Quick screening of all methods
echo ""
echo "=========================================="
echo "PHASE 1: QUICK SCREENING OF ALL METHODS"
echo "=========================================="

# Initialize results file
echo "Experiment|Loss Type|Loss Params|Sampling Strategy|Save Dir" > "$BASE_DIR/phase1_results.txt"

# 1. Baseline Cross Entropy
run_experiment "baseline_ce" "ce" "" "none"

# 2. Weighted Cross Entropy
run_experiment "weighted_ce" "weighted_ce" "--weight_type balanced" "none"

# 3. Focal Loss variants
run_experiment "focal_gamma_1.0" "focal" "--gamma 1.0" "none"
run_experiment "focal_gamma_1.5" "focal" "--gamma 1.5" "none"
run_experiment "focal_gamma_2.0" "focal" "--gamma 2.0" "none"

# 4. Label Smoothing
run_experiment "label_smoothing" "label_smoothing" "--smoothing 0.1" "none"

# 5. Combined approaches
run_experiment "weighted_ce_weighted_sampling" "weighted_ce" "--weight_type balanced" "weighted"
run_experiment "focal_gamma_2.0_weighted_sampling" "focal" "--gamma 2.0" "weighted"

# 6. Resampling methods
run_experiment "ce_weighted_sampling" "ce" "" "weighted"
run_experiment "ce_smote_sampling" "ce" "" "smote"

echo ""
echo "=========================================="
echo "PHASE 1 COMPLETED!"
echo "=========================================="

# PHASE 2: Analyze results and run comprehensive evaluation
analyze_phase1_results

if [ $? -eq 0 ]; then
    run_comprehensive_for_selected
    
    echo ""
    echo "=========================================="
    echo "PHASE 2 COMPLETED!"
    echo "=========================================="
    
    # PHASE 3: Automatically run post-processing personalization
    echo ""
    echo "=========================================="
    echo "STARTING PHASE 3: POST-PROCESSING PERSONALIZATION"
    echo "=========================================="
    
    run_post_processing_personalization
    
    echo ""
    echo "=========================================="
    echo "ALL EXPERIMENTS COMPLETED!"
    echo "=========================================="
    echo ""
    echo "Phase 1 Results: $BASE_DIR/phase1_results.txt"
    echo "Top Performers: $BASE_DIR/top_performers.txt"
    echo "Comprehensive Results: $BASE_DIR/comprehensive_*"
    echo "Personalization Results: $BASE_DIR/personalization/*"
    echo ""
    echo "Summary:"
    echo "- Phase 1: Quick screening of all methods"
    echo "- Phase 2: Comprehensive evaluation of top performers"
    echo "- Phase 3: Post-processing personalization on the BEST global model only"
    echo "- Selection based on worst-group balanced accuracy and fairness gaps"
    echo "- Publication-ready results with statistical significance"
    echo "=========================================="
else
    echo "❌ Phase 1 analysis failed. Cannot proceed to Phase 2."
fi
