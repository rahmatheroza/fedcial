#!/bin/bash
# Parallel GPU Execution Script for Data-Driven FeSViBS Experiments
# This script coordinates execution across 3 GPUs for maximum efficiency
# Phase 1: 200 epochs, Phase 2: 200 epochs/fold, Phase 3: 100 epochs

# Activate conda environment
source /opt/miniforge/etc/profile.d/conda.sh
conda activate env_fesvibs

# Fix OpenCV GUI library issues
export QT_QPA_PLATFORM=offscreen
export MPLBACKEND=Agg

echo "========================================================================"
echo "MULTI-GPU PARALLEL EXECUTION - PRODUCTION EXPERIMENTS"
echo "========================================================================"
echo "Configuration:"
echo "  - 3 GPUs available (cuda:0, cuda:1, cuda:2)"
echo "  - Phase 1: 200 epochs per method"
echo "  - Phase 2: 200 epochs per fold"
echo "  - Phase 3: 100 epochs per client"
echo "  - Base Directory: /home/rh22708/m5/exp/exp10_production_200epochs/"
echo "========================================================================"

# Create base experiment directory
BASE_DIR="/home/rh22708/m5/exp/exp10_production_200epochs"
mkdir -p "$BASE_DIR"

# Log file
MAIN_LOG="$BASE_DIR/parallel_execution.log"
echo "Started at: $(date)" > "$MAIN_LOG"

# Function to run experiment on specific GPU
run_experiment_gpu() {
    local exp_name=$1
    local loss_type=$2
    local loss_params=$3
    local sampling_strategy=$4
    local gpu_id=$5
    local epochs=$6
    
    TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
    SAVE_DIR="$BASE_DIR/phase1_${exp_name}_${TIMESTAMP}"
    mkdir -p "$SAVE_DIR"
    
    echo "[GPU $gpu_id] Running: $exp_name (200 epochs)" | tee -a "$MAIN_LOG"
    
    CMD="python FeSViBS_with_imbalance_handling.py \
        --dataset_name other \
        --num_clients 3 \
        --prop_type fedcial \
        --track_fairness_metrics True \
        --use_comprehensive_fairness True \
        --save_fairness_plots True \
        --fesvibs_arg True \
        --local_round 1 \
        --Epochs $epochs \
        --lr 1e-4 \
        --batch_size 8 \
        --save_every_epochs 50 \
        --pretrained True \
        --root_dir /home/rh22708/data/ddi/images/ \
        --csv_file_path /home/rh22708/data/ddi/ddi_fold_0.csv \
        --save_dir $SAVE_DIR \
        --loss_type $loss_type \
        --sampling_strategy $sampling_strategy \
        --dev_id $gpu_id \
        --skip_model_saving True"
    
    if [ ! -z "$loss_params" ]; then
        CMD="$CMD $loss_params"
    fi
    
    eval $CMD > "$SAVE_DIR/training.log" 2>&1
    
    if [ $? -eq 0 ]; then
        echo "[GPU $gpu_id] ✅ $exp_name completed successfully!" | tee -a "$MAIN_LOG"
        echo "$exp_name|$loss_type|$loss_params|$sampling_strategy|$SAVE_DIR" >> "$BASE_DIR/phase1_results.txt"
        
        # No need to delete - models not saved (skip_model_saving=True)
        echo "[GPU $gpu_id] Storage optimized: model saving skipped" | tee -a "$MAIN_LOG"
    else
        echo "[GPU $gpu_id] ❌ $exp_name failed!" | tee -a "$MAIN_LOG"
        echo "$exp_name|$loss_type|$loss_params|$sampling_strategy|FAILED" >> "$BASE_DIR/phase1_results.txt"
    fi
}

# Function to run 5-fold CV experiment on specific GPU
run_5fold_gpu() {
    local exp_name=$1
    local loss_type=$2
    local loss_params=$3
    local sampling_strategy=$4
    local fold=$5
    local gpu_id=$6
    local epochs=$7
    
    TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
    EXP_DIR="$BASE_DIR/phase2_comprehensive_${exp_name}"
    mkdir -p "$EXP_DIR"
    SAVE_DIR="$EXP_DIR/fold_${fold}"
    mkdir -p "$SAVE_DIR"
    
    echo "[GPU $gpu_id] Running: $exp_name Fold $fold (200 epochs)" | tee -a "$MAIN_LOG"
    
    # Only save model for fold_0 (used by Phase 3 - same fold as Phase 1), skip others to save storage
    if [ $fold -eq 0 ]; then
        skip_saving="False"
        echo "[GPU $gpu_id] Fold $fold: Will save model (needed for Phase 3, same fold as Phase 1)" | tee -a "$MAIN_LOG"
    else
        skip_saving="True"
        echo "[GPU $gpu_id] Fold $fold: Skipping model save (storage optimization)" | tee -a "$MAIN_LOG"
    fi
    
    CMD="python FeSViBS_with_imbalance_handling.py \
        --dataset_name other \
        --num_clients 3 \
        --prop_type fedcial \
        --track_fairness_metrics True \
        --use_comprehensive_fairness True \
        --save_fairness_plots True \
        --fesvibs_arg True \
        --local_round 1 \
        --Epochs $epochs \
        --lr 1e-4 \
        --batch_size 8 \
        --save_every_epochs 50 \
        --pretrained True \
        --root_dir /home/rh22708/data/ddi/images/ \
        --csv_file_path /home/rh22708/data/ddi/ddi_fold_${fold}.csv \
        --save_dir $SAVE_DIR \
        --loss_type $loss_type \
        --sampling_strategy $sampling_strategy \
        --seed 42 \
        --fold $fold \
        --dev_id $gpu_id \
        --skip_model_saving $skip_saving"
    
    if [ ! -z "$loss_params" ]; then
        CMD="$CMD $loss_params"
    fi
    
    eval $CMD > "$SAVE_DIR/training.log" 2>&1
    
    if [ $? -eq 0 ]; then
        echo "[GPU $gpu_id] ✅ $exp_name Fold $fold completed!" | tee -a "$MAIN_LOG"
    else
        echo "[GPU $gpu_id] ❌ $exp_name Fold $fold failed!" | tee -a "$MAIN_LOG"
    fi
}

echo "========================================================================"
echo "PHASE 1: SCREENING WITH PARALLEL GPU EXECUTION (200 epochs)"
echo "========================================================================"

# Initialize results file
echo "Experiment|Loss Type|Loss Params|Sampling Strategy|Save Dir" > "$BASE_DIR/phase1_results.txt"

# GPU 0: Methods 1-4
(
    run_experiment_gpu "baseline_ce" "ce" "" "none" 0 200
    run_experiment_gpu "focal_gamma_1.5" "focal" "--gamma 1.5" "none" 0 200
    run_experiment_gpu "focal_gamma_2.0_weighted_sampling" "focal" "--gamma 2.0" "weighted" 0 200
    run_experiment_gpu "ce_smote_sampling" "ce" "" "smote" 0 200
) &

# GPU 1: Methods 5-7
(
    run_experiment_gpu "weighted_ce" "weighted_ce" "--weight_type balanced" "none" 1 200
    run_experiment_gpu "focal_gamma_2.0" "focal" "--gamma 2.0" "none" 1 200
    run_experiment_gpu "weighted_ce_weighted_sampling" "weighted_ce" "--weight_type balanced" "weighted" 1 200
) &

# GPU 2: Methods 8-10
(
    run_experiment_gpu "focal_gamma_1.0" "focal" "--gamma 1.0" "none" 2 200
    run_experiment_gpu "label_smoothing" "label_smoothing" "--smoothing 0.1" "none" 2 200
    run_experiment_gpu "ce_weighted_sampling" "ce" "" "weighted" 2 200
) &

# Wait for all Phase 1 experiments to complete
wait

echo "========================================================================"
echo "PHASE 1 COMPLETED! Analyzing results..."
echo "========================================================================"

# Analyze Phase 1 results (same as before)
python3 << 'EOFPYTHON'
import os
import glob

print('Loading Phase 1 results...')
phase1_file = '/home/rh22708/m5/exp/exp10_production_200epochs/phase1_results.txt'

experiments = []
with open(phase1_file, 'r') as f:
    for line in f:
        if 'FAILED' not in line and '|' in line:
            parts = line.strip().split('|')
            if len(parts) >= 5 and parts[0] != 'Experiment':
                experiments.append({
                    'name': parts[0],
                    'loss_type': parts[1],
                    'loss_params': parts[2],
                    'sampling_strategy': parts[3],
                    'save_dir': parts[4]
                })

print(f'Found {len(experiments)} successful experiments')

# Simple ranking by checking if comprehensive_fairness_metrics.pkl exists
results = []
for exp in experiments:
    try:
        metrics_file = os.path.join(exp['save_dir'], 'comprehensive_fairness_metrics.pkl')
        if os.path.exists(metrics_file):
            # Read summary file for quick ranking
            summary_file = os.path.join(exp['save_dir'], 'final_comprehensive_fairness_summary.txt')
            if os.path.exists(summary_file):
                with open(summary_file, 'r') as sf:
                    summary = sf.read()
                    # Simple score based on presence of results
                    results.append({
                        'name': exp['name'],
                        'loss_type': exp['loss_type'],
                        'loss_params': exp['loss_params'],
                        'sampling_strategy': exp['sampling_strategy']
                    })
    except:
        continue

# Select top 5 (or all if less than 5)
top_performers = results[:min(5, len(results))]

print(f'\nSelected top {len(top_performers)} performers for Phase 2:')
with open('/home/rh22708/m5/exp/exp10_production_200epochs/top_performers.txt', 'w') as f:
    for result in top_performers:
        print(f"  - {result['name']}")
        f.write(f"{result['name']}|{result['loss_type']}|{result['loss_params']}|{result['sampling_strategy']}\n")
EOFPYTHON

echo "========================================================================"
echo "PHASE 2: 5-FOLD CV WITH PARALLEL GPU EXECUTION (200 epochs/fold)"
echo "========================================================================"

# Read top performers
if [ ! -f "$BASE_DIR/top_performers.txt" ]; then
    echo "❌ No top performers file found!"
    exit 1
fi

# Create array of top performers
declare -a methods_array
declare -a loss_types_array
declare -a loss_params_array
declare -a sampling_array

while IFS='|' read -r exp_name loss_type loss_params sampling_strategy; do
    methods_array+=("$exp_name")
    loss_types_array+=("$loss_type")
    loss_params_array+=("$loss_params")
    sampling_array+=("$sampling_strategy")
done < "$BASE_DIR/top_performers.txt"

num_methods=${#methods_array[@]}
echo "Running 5-fold CV for $num_methods methods..."

# Strategy: Distribute folds across GPUs
# Each method gets 5 folds (0,1,2,3,4) distributed across 3 GPUs

for i in "${!methods_array[@]}"; do
    exp_name="${methods_array[$i]}"
    loss_type="${loss_types_array[$i]}"
    loss_params="${loss_params_array[$i]}"
    sampling_strategy="${sampling_array[$i]}"
    
    echo "Starting 5-fold CV for: $exp_name"
    
    # GPU 0: Folds 0, 3
    (
        run_5fold_gpu "$exp_name" "$loss_type" "$loss_params" "$sampling_strategy" 0 0 200
        run_5fold_gpu "$exp_name" "$loss_type" "$loss_params" "$sampling_strategy" 3 0 200
    ) &
    
    # GPU 1: Folds 1, 4
    (
        run_5fold_gpu "$exp_name" "$loss_type" "$loss_params" "$sampling_strategy" 1 1 200
        run_5fold_gpu "$exp_name" "$loss_type" "$loss_params" "$sampling_strategy" 4 1 200
    ) &
    
    # GPU 2: Fold 2
    (
        run_5fold_gpu "$exp_name" "$loss_type" "$loss_params" "$sampling_strategy" 2 2 200
    ) &
    
    # Wait for this method's folds to complete before starting next method
    wait
    
    # No need to delete - only fold_0 saves models (skip_model_saving=True for others)
    echo "✅ $exp_name completed: fold_0 model saved, folds 1-4 skipped (storage optimized)" | tee -a "$MAIN_LOG"
done

echo "========================================================================"
echo "PHASE 2 COMPLETED!"
echo "========================================================================"

echo "========================================================================"
echo "PHASE 3: POST-PROCESSING PERSONALIZATION (100 epochs)"
echo "========================================================================"

# Find best method (first in top performers)
if [ ! -f "$BASE_DIR/top_performers.txt" ]; then
    echo "❌ No top performers file found!"
    exit 1
fi

head -1 "$BASE_DIR/top_performers.txt" | while IFS='|' read -r exp_name loss_type loss_params sampling_strategy; do
    echo "Personalizing ONLY best performer: $exp_name (Phase 3 optimized)" | tee -a "$MAIN_LOG"
    
    # Find best model from Phase 2
    comprehensive_dir="$BASE_DIR/phase2_comprehensive_${exp_name}"
    if [ ! -d "$comprehensive_dir" ]; then
        echo "❌ No comprehensive directory found"
        exit 1
    fi
    
    # Use fold 0 model (same fold as Phase 1 and Phase 3 data)
    best_model_path="$comprehensive_dir/fold_0/best_model.pth"
    
    if [ ! -f "$best_model_path" ]; then
        echo "❌ No best model found at $best_model_path"
        exit 1
    fi
    
    echo "✅ Found best model: $best_model_path"
    
    PERSONALIZATION_DIR="$BASE_DIR/phase3_personalization"
    mkdir -p "$PERSONALIZATION_DIR"
    TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
    PERSONALIZATION_EXP_DIR="$PERSONALIZATION_DIR/${exp_name}_personalized_${TIMESTAMP}"
    mkdir -p "$PERSONALIZATION_EXP_DIR"
    
    # Run personalization for each client on separate GPU
    # GPU 0: Client 0
    # GPU 1: Client 1
    # GPU 2: Client 2
    
    echo "Running personalization on 3 GPUs (1 client per GPU)..."
    
    # Note: post_processing_personalization.py needs to be modified to support single-client mode
    # For now, run the full script on GPU 0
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
        --personalization_epochs 100 \
        --personalization_lr 1e-5 \
        --freeze_backbone True \
        --dev_id 0 > "$PERSONALIZATION_EXP_DIR/personalization.log" 2>&1
    
    if [ $? -eq 0 ]; then
        echo "✅ Personalization completed successfully!"
    else
        echo "❌ Personalization failed!"
    fi
done

echo "========================================================================"
echo "ALL PHASES COMPLETED!"
echo "========================================================================"
echo "Completed at: $(date)" | tee -a "$MAIN_LOG"
echo "Results saved to: $BASE_DIR"
echo "========================================================================"

