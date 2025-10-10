# Experimental Design: 5-Fold Cross-Validation (Paper-Quality)

## Current Design (For Paper Submission)

### **Phase 1: Quick Screening**
- **10 methods** (baseline CE, weighted CE, focal loss variants, label smoothing, sampling combinations)
- **200 epochs** each
- **Fold 0 only** (quick screening on single split)
- **Output**: Top 5 performers ranked by fairness score

### **Phase 2: Rigorous 5-Fold Cross-Validation**
- **Top 5 performers** from Phase 1
- **5 folds** (0, 1, 2, 3, 4) - gold standard for medical imaging
- **200 epochs** per fold
- **Fixed seed (42)** for reproducibility
- **Total**: 5 methods × 5 folds = 25 comprehensive training runs

### **Phase 3: Post-processing Personalization**
- **Best method** from Phase 2 (based on worst-group balanced accuracy - accuracy gap penalty)
- **100 epochs** of client-specific fine-tuning
- **Frozen backbone** approach
- **Learning rate**: 1×10⁻⁵
- **Output**: 3 personalized models (one per FST client group)

## Rationale for 5-Fold Cross-Validation

### **Why 5-Fold CV over Multiple Seeds:**

1. **Medical Imaging Standard**: Cross-validation is the gold standard for evaluating medical AI models
2. **True Generalization**: Tests performance across different data partitions, not just different initializations
3. **Small Dataset Considerations**: Uses all data for both training and testing
4. **Fairness Validation**: Ensures fairness metrics are not dependent on a single lucky/unlucky split
5. **Publication Acceptance**: Reviewers expect CV for medical imaging papers
6. **Robustness**: Low standard deviations across folds indicate stable, generalizable performance

### **Why Fixed Seed (42):**
- Removes initialization variance to focus on data partition effects
- Ensures fair comparison across methods
- Maintains reproducibility

## Statistical Analysis

With 5-fold CV, we report:
- **Mean ± Standard Deviation** across folds
- **Paired t-tests** for statistical significance (p-values)
- **Confidence intervals** for key metrics
- **Per-fold results** showing consistency

## Expected Results Format

```
Method: focal_gamma_2.0
Overall BAcc: 0.851 ± 0.012
Worst-Group BAcc: 0.789 ± 0.018
Accuracy Gap: 0.117 ± 0.021

Statistical test vs baseline: p < 0.01
```

## Code vs. Paper Configuration

### **For Testing (Current Code Setting):**
- **1 epoch** in all phases (fast iteration for debugging)
- Same experimental structure

### **For Paper Results:**
- **Phase 1 & 2**: 200 epochs (sufficient for convergence)
- **Phase 3**: 100 epochs (personalization fine-tuning)
- Change in code: Update `--Epochs 1` to `--Epochs 200` (Phase 1&2) and `--personalization_epochs 1` to `--personalization_epochs 100` (Phase 3)

## Computational Requirements

### **Total Training Runs:**
- Phase 1: 10 experiments × 200 epochs
- Phase 2: 5 methods × 5 folds × 200 epochs = 5,000 epochs per method
- Phase 3: 1 method × 100 epochs personalization

### **Estimated Time:**
(Assuming ~10 min per epoch with current setup)
- Phase 1: ~33 hours (10 methods × 200 epochs)
- Phase 2: ~167 hours per method × 5 methods = ~835 hours total
- Phase 3: ~17 hours

**Total**: ~885 hours (~37 days) of GPU time

## Advantages of This Design

1. ✅ **Publication-Ready**: Meets standards for medical imaging conferences/journals
2. ✅ **Rigorous Validation**: Tests generalization across data partitions
3. ✅ **Fairness Assessment**: Ensures fairness is not split-dependent
4. ✅ **Statistical Power**: Sufficient for significance testing
5. ✅ **Efficient Screening**: Phase 1 quickly identifies promising methods before expensive Phase 2
6. ✅ **Comprehensive Story**: Preprocessing (Phase 1&2) + Post-processing (Phase 3)

## Implementation Status

- ✅ Script updated: `run_data_driven_experiments.sh`
- ✅ Paper updated: `experiments_paper.tex` with placeholder results
- ✅ Using 1 epoch for testing (change to 200/100 for final runs)
- ✅ 5-fold CV structure implemented
- ✅ Single best method personalization

## How to Run for Final Paper Results

1. **Test first** (current 1-epoch setting):
   ```bash
   bash run_data_driven_experiments.sh
   ```

2. **For paper results**, update epochs in script:
   - Line 52: `--Epochs 1` → `--Epochs 200` (Phase 1)
   - Line 268: `--Epochs 1` → `--Epochs 200` (Phase 2)
   - Line 374: `--personalization_epochs 1` → `--personalization_epochs 100` (Phase 3)

3. **Run full experiment**:
   ```bash
   bash run_data_driven_experiments.sh
   ```

This design balances scientific rigor with computational efficiency, providing publication-quality results with proper statistical validation.
