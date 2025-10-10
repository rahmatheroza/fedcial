"""
Comprehensive Fairness Metrics for FedCIAL
Tracks performance across Fitzpatrick Skin Type (FST) categories
"""

import torch
import numpy as np
from collections import defaultdict
import matplotlib.pyplot as plt
try:
    import seaborn as sns
    HAS_SEABORN = True
except ImportError:
    HAS_SEABORN = False

class ComprehensiveFairnessMetrics:
    def __init__(self, num_fst=6, fst_config=None, class_names=None, num_classes=2):
        self.num_fst = num_fst
        self.fst_config = fst_config
        self.class_names = class_names or [f'Class_{i}' for i in range(num_classes)]
        self.num_classes = num_classes
        self.metrics_history = defaultdict(list)
        self.current_metrics = {}
        
    def calculate_comprehensive_metrics(self, predictions, labels, fst_labels, y_prob, epoch, client_idx, fold, seed, phase):
        """Calculate comprehensive fairness metrics"""
        # Convert to numpy arrays
        if torch.is_tensor(predictions):
            predictions = predictions.detach().cpu().numpy()
        if torch.is_tensor(labels):
            labels = labels.detach().cpu().numpy()
        if torch.is_tensor(fst_labels):
            fst_labels = fst_labels.detach().cpu().numpy()
        if torch.is_tensor(y_prob):
            y_prob = y_prob.detach().cpu().numpy()
        
        # Calculate basic metrics
        accuracy = (predictions == labels).mean()
        
        # Calculate FST-specific metrics
        fst_metrics = {}
        for fst in range(self.num_fst):
            mask = fst_labels == fst
            if mask.sum() > 0:
                fst_pred = predictions[mask]
                fst_true = labels[mask]
                fst_acc = (fst_pred == fst_true).mean()
                fst_metrics[f'fst_{fst}_accuracy'] = fst_acc
                fst_metrics[f'fst_{fst}_count'] = mask.sum()
            else:
                fst_metrics[f'fst_{fst}_accuracy'] = 0.0
                fst_metrics[f'fst_{fst}_count'] = 0
        
        # Calculate fairness gaps
        accuracies = [fst_metrics[f'fst_{fst}_accuracy'] for fst in range(self.num_fst) if fst_metrics[f'fst_{fst}_count'] > 0]
        if len(accuracies) > 1:
            fairness_gap = max(accuracies) - min(accuracies)
        else:
            fairness_gap = 0.0
        
        # Store metrics
        metrics = {
            'accuracy': accuracy,
            'fairness_gap': fairness_gap,
            'epoch': epoch,
            'client_idx': client_idx,
            'fold': fold,
            'seed': seed,
            'phase': phase,
            **fst_metrics
        }
        
        # Store in history
        key = f"client_{client_idx}_fold_{fold}_seed_{seed}"
        self.metrics_history[key].append(metrics)
        
        return metrics
    
    def get_comprehensive_summary(self):
        """Get a summary of comprehensive fairness metrics"""
        if not self.metrics_history:
            return "No metrics collected yet."
        
        summary = "=== COMPREHENSIVE FAIRNESS METRICS SUMMARY ===\n"
        
        # Calculate overall performance
        all_accuracies = []
        all_fairness_gaps = []
        
        for key, metrics_list in self.metrics_history.items():
            if metrics_list:
                latest = metrics_list[-1]
                all_accuracies.append(latest['accuracy'])
                all_fairness_gaps.append(latest['fairness_gap'])
        
        if all_accuracies:
            summary += f"Overall Performance:\n"
            summary += f"  Overall Accuracy: {np.mean(all_accuracies):.4f}\n"
            summary += f"  Average Fairness Gap: {np.mean(all_fairness_gaps):.4f}\n\n"
        
        # FST-specific performance
        summary += "FST-Specific Performance:\n"
        for fst in range(self.num_fst):
            fst_accs = []
            fst_counts = []
            
            for key, metrics_list in self.metrics_history.items():
                if metrics_list:
                    latest = metrics_list[-1]
                    fst_accs.append(latest.get(f'fst_{fst}_accuracy', 0.0))
                    fst_counts.append(latest.get(f'fst_{fst}_count', 0))
            
            if fst_accs:
                avg_acc = np.mean(fst_accs)
                total_count = np.sum(fst_counts)
                summary += f"  FST {fst}: Acc={avg_acc:.4f} (n={total_count})\n"
        
        return summary
    
    def save_comprehensive_results(self, filepath):
        """Save comprehensive results to pickle file"""
        import pickle
        with open(filepath, 'wb') as f:
            pickle.dump(dict(self.metrics_history), f)
    
    def export_to_csv(self, filepath):
        """Export results to CSV"""
        import pandas as pd
        
        all_data = []
        for key, metrics_list in self.metrics_history.items():
            for metrics in metrics_list:
                row = {
                    'key': key,
                    'epoch': metrics['epoch'],
                    'client_idx': metrics['client_idx'],
                    'fold': metrics['fold'],
                    'seed': metrics['seed'],
                    'phase': metrics['phase'],
                    'accuracy': metrics['accuracy'],
                    'fairness_gap': metrics['fairness_gap']
                }
                
                # Add FST-specific metrics
                for fst in range(self.num_fst):
                    row[f'fst_{fst}_accuracy'] = metrics.get(f'fst_{fst}_accuracy', 0.0)
                    row[f'fst_{fst}_count'] = metrics.get(f'fst_{fst}_count', 0)
                
                all_data.append(row)
        
        if all_data:
            df = pd.DataFrame(all_data)
            df.to_csv(filepath, index=False)
    
    def load_comprehensive_results(self, filepath):
        """Load comprehensive results from pickle file"""
        import pickle
        try:
            with open(filepath, 'rb') as f:
                loaded_data = pickle.load(f)
                self.metrics_history.update(loaded_data)
                return True
        except Exception as e:
            print(f"Error loading results from {filepath}: {e}")
            return False
    
    def plot_comprehensive_fairness_trends(self, save_path=None, show_plots=False):
        """Plot comprehensive fairness trends"""
        if not self.metrics_history:
            print("No metrics to plot.")
            return
        
        # Create plots for each client/fold/seed combination
        for key, metrics_list in self.metrics_history.items():
            if len(metrics_list) > 1:  # Need multiple epochs to plot trends
                epochs = [m['epoch'] for m in metrics_list]
                accuracies = [m['accuracy'] for m in metrics_list]
                fairness_gaps = [m['fairness_gap'] for m in metrics_list]
                
                plt.figure(figsize=(12, 4))
                
                plt.subplot(1, 2, 1)
                plt.plot(epochs, accuracies, 'b-', label='Accuracy')
                plt.xlabel('Epoch')
                plt.ylabel('Accuracy')
                plt.title(f'Accuracy Trend - {key}')
                plt.legend()
                plt.grid(True)
                
                plt.subplot(1, 2, 2)
                plt.plot(epochs, fairness_gaps, 'r-', label='Fairness Gap')
                plt.xlabel('Epoch')
                plt.ylabel('Fairness Gap')
                plt.title(f'Fairness Gap Trend - {key}')
                plt.legend()
                plt.grid(True)
                
                plt.tight_layout()
                
                if save_path:
                    plt.savefig(f"{save_path}_{key}.png", dpi=150, bbox_inches='tight')
                
                if show_plots:
                    plt.show()
                else:
                    plt.close()
