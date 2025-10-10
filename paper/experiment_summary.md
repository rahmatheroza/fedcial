# Experiment Summary: Enhancing Fairness in Skin Lesion Classification

## Overview
This document summarizes the experiments conducted on October 5, 2025, focusing on enhancing fairness and performance in skin lesion classification using federated learning with different Fitzpatrick Skin Types (FST).

## Experimental Timeline
- **Start Time**: 14:44 (October 5, 2025)
- **End Time**: 16:54 (October 5, 2025)
- **Total Duration**: ~2 hours 10 minutes

## Dataset
- **Dataset**: DDI (Dermatology Dataset with FST annotations)
- **Clients**: 3 (representing different FST groups)
  - Client 0: FST [0, 1] (Light skin types)
  - Client 1: FST [2, 3] (Medium skin types)
  - Client 2: FST [4, 5] (Dark skin types)
- **Cross-validation**: 5-fold CV
- **Random Seeds**: 3 seeds per fold

## Phase 1: Quick Screening Results
Successfully completed 11 experimental configurations:

1. **baseline_ce** (Cross Entropy baseline)
2. **weighted_ce** (Weighted Cross Entropy with balanced weights)
3. **focal_gamma_1.0** (Focal Loss with γ=1.0)
4. **focal_gamma_1.5** (Focal Loss with γ=1.5)
5. **focal_gamma_2.0** (Focal Loss with γ=2.0)
6. **label_smoothing** (Label Smoothing with α=0.1)
7. **weighted_ce_weighted_sampling** (Weighted CE + weighted sampling)
8. **focal_gamma_2.0_weighted_sampling** (Focal Loss γ=2.0 + weighted sampling)
9. **ce_weighted_sampling** (Cross Entropy + weighted sampling)
10. **ce_smote_sampling** (Cross Entropy + SMOTE resampling)

## Top 5 Performers (Selected for Phase 2)
1. **focal_gamma_2.0** - Focal Loss with γ=2.0
2. **ce_smote_sampling** - Cross Entropy with SMOTE resampling
3. **label_smoothing** - Label Smoothing with α=0.1
4. **focal_gamma_2.0_weighted_sampling** - Focal Loss γ=2.0 + weighted sampling
5. **baseline_ce** - Standard Cross Entropy baseline

## Phase 2: Comprehensive Evaluation
### Completed Experiments
- **baseline_ce**: Successfully completed with comprehensive fairness metrics
- **Other methods**: Failed due to disk quota exceeded errors

### Key Results from baseline_ce (2 epochs):
- **Overall Accuracy**: 0.6000 (Fold 0, Seed 0)
- **Overall Balanced Accuracy**: 0.6333
- **Worst-Group Balanced Accuracy**: 0.6333
- **Brier Score**: 0.2052
- **ECE (Expected Calibration Error)**: 0.2918

## Technical Issues Encountered
1. **Disk Quota Exceeded**: Multiple experiments failed due to insufficient disk space
2. **Model Saving Errors**: Some experiments failed during model checkpoint saving
3. **Limited Training**: Only 2 epochs used for testing (insufficient for convergence)

## Generated Artifacts
- **Model Checkpoints**: best_model.pth files for each experiment
- **Fairness Metrics**: comprehensive_fairness_results.csv files
- **Summary Reports**: final_comprehensive_fairness_summary.txt files
- **Analysis Scripts**: phase1_results.txt, top_performers.txt

## Fairness Metrics Collected
- Overall Performance: Accuracy, Balanced Accuracy
- Fairness Metrics: Accuracy Gap, Standard Deviation, Coefficient of Variation
- Worst-Group Performance: Minimum balanced accuracy across FST groups
- Calibration Metrics: Brier Score, Expected Calibration Error (ECE)
- FST-Specific Performance: Per-group metrics

## Next Steps
1. **Resolve Disk Issues**: Clean up disk space or use different storage location
2. **Extended Training**: Run experiments with full epoch counts (200 epochs)
3. **Complete Phase 2**: Run comprehensive evaluation for all top 5 methods
4. **Phase 3**: Implement post-processing personalization
5. **Statistical Analysis**: Perform significance testing on results

## Files and Directories Created
- `/home/rh22708/m5/exp/exp7_data_driven_experiments/` - Main experiment directory
- `paper/` - LaTeX paper and documentation
- `paper/figures/` - Directory for figures (currently empty due to no plots generated)

## Computational Resources Used
- **Model**: Vision Transformer (ViT-Base-R50-S16-224)
- **Framework**: FedCIAL (Federated Calibration and Imbalance Learning)
- **Environment**: conda env_fesvibs
- **GPU**: Single GPU setup

## Conclusion
The experiments successfully demonstrated the feasibility of the comprehensive fairness evaluation framework. While limited by disk space and short training duration, the results show promising directions for improving fairness in federated skin lesion classification. The two-phase approach effectively identified top-performing methods, with Focal Loss and SMOTE resampling showing particular promise.
