"""
Comprehensive evaluation metrics for class imbalance experiments
"""

import torch
import numpy as np
from sklearn.metrics import (
    balanced_accuracy_score, classification_report, confusion_matrix,
    precision_recall_fscore_support, roc_auc_score, average_precision_score
)
from sklearn.metrics import precision_score, recall_score, f1_score
import matplotlib.pyplot as plt
import seaborn as sns
from collections import defaultdict, Counter
import pandas as pd
from typing import Dict, List, Tuple, Optional


class ImbalanceEvaluator:
    """
    Comprehensive evaluator for class imbalance experiments
    """
    
    def __init__(self, class_names=None, num_classes=2):
        self.class_names = class_names or [f'Class_{i}' for i in range(num_classes)]
        self.num_classes = num_classes
        self.results_history = defaultdict(list)
        
    def evaluate_predictions(self, y_true, y_pred, y_prob=None, 
                           client_id=None, epoch=None, phase='test'):
        """
        Evaluate predictions and store results
        """
        # Convert to numpy if needed
        if isinstance(y_true, torch.Tensor):
            y_true = y_true.cpu().numpy()
        if isinstance(y_pred, torch.Tensor):
            y_pred = y_pred.cpu().numpy()
        if y_prob is not None and isinstance(y_prob, torch.Tensor):
            y_prob = y_prob.cpu().numpy()
        
        # Calculate metrics
        metrics = self._calculate_metrics(y_true, y_pred, y_prob)
        
        # Add metadata
        metrics['client_id'] = client_id
        metrics['epoch'] = epoch
        metrics['phase'] = phase
        
        # Store results
        self.results_history[phase].append(metrics)
        
        return metrics
    
    def _calculate_metrics(self, y_true, y_pred, y_prob=None):
        """Calculate comprehensive metrics"""
        metrics = {}
        
        # Basic metrics
        metrics['balanced_accuracy'] = balanced_accuracy_score(y_true, y_pred)
        metrics['accuracy'] = (y_true == y_pred).mean()
        
        # Per-class metrics
        precision, recall, f1, support = precision_recall_fscore_support(
            y_true, y_pred, average=None, zero_division=0
        )
        
        for i in range(self.num_classes):
            metrics[f'precision_class_{i}'] = precision[i] if i < len(precision) else 0
            metrics[f'recall_class_{i}'] = recall[i] if i < len(recall) else 0
            metrics[f'f1_class_{i}'] = f1[i] if i < len(f1) else 0
            metrics[f'support_class_{i}'] = support[i] if i < len(support) else 0
        
        # Macro averages
        metrics['macro_precision'] = np.mean(precision)
        metrics['macro_recall'] = np.mean(recall)
        metrics['macro_f1'] = np.mean(f1)
        
        # Micro averages
        metrics['micro_precision'] = precision_score(y_true, y_pred, average='micro', zero_division=0)
        metrics['micro_recall'] = recall_score(y_true, y_pred, average='micro', zero_division=0)
        metrics['micro_f1'] = f1_score(y_true, y_pred, average='micro', zero_division=0)
        
        # Weighted averages
        metrics['weighted_precision'] = precision_score(y_true, y_pred, average='weighted', zero_division=0)
        metrics['weighted_recall'] = recall_score(y_true, y_pred, average='weighted', zero_division=0)
        metrics['weighted_f1'] = f1_score(y_true, y_pred, average='weighted', zero_division=0)
        
        # Class distribution
        class_counts = Counter(y_true)
        total_samples = len(y_true)
        for i in range(self.num_classes):
            count = class_counts.get(i, 0)
            metrics[f'class_{i}_count'] = count
            metrics[f'class_{i}_ratio'] = count / total_samples if total_samples > 0 else 0
        
        # Imbalance ratio
        if len(class_counts) > 1:
            max_count = max(class_counts.values())
            min_count = min(class_counts.values())
            metrics['imbalance_ratio'] = max_count / min_count if min_count > 0 else float('inf')
        else:
            metrics['imbalance_ratio'] = 1.0
        
        # ROC AUC (if probabilities available)
        if y_prob is not None:
            try:
                if self.num_classes == 2:
                    metrics['roc_auc'] = roc_auc_score(y_true, y_prob[:, 1])
                    metrics['average_precision'] = average_precision_score(y_true, y_prob[:, 1])
                else:
                    metrics['roc_auc_macro'] = roc_auc_score(y_true, y_prob, average='macro', multi_class='ovr')
                    metrics['roc_auc_weighted'] = roc_auc_score(y_true, y_prob, average='weighted', multi_class='ovr')
            except:
                metrics['roc_auc'] = 0.0
                metrics['average_precision'] = 0.0
        
        return metrics
    
    def get_summary_statistics(self, phase='test'):
        """Get summary statistics for a phase"""
        if phase not in self.results_history or not self.results_history[phase]:
            return {}
        
        results = self.results_history[phase]
        
        # Convert to DataFrame for easier analysis
        df = pd.DataFrame(results)
        
        summary = {}
        for metric in ['balanced_accuracy', 'macro_f1', 'micro_f1', 'weighted_f1']:
            if metric in df.columns:
                summary[f'{metric}_mean'] = df[metric].mean()
                summary[f'{metric}_std'] = df[metric].std()
                summary[f'{metric}_min'] = df[metric].min()
                summary[f'{metric}_max'] = df[metric].max()
        
        return summary
    
    def get_client_performance(self, phase='test'):
        """Get performance breakdown by client"""
        if phase not in self.results_history or not self.results_history[phase]:
            return {}
        
        results = self.results_history[phase]
        df = pd.DataFrame(results)
        
        if 'client_id' not in df.columns:
            return {}
        
        client_performance = {}
        for client_id in df['client_id'].unique():
            client_data = df[df['client_id'] == client_id]
            client_performance[client_id] = {
                'balanced_accuracy': client_data['balanced_accuracy'].mean(),
                'macro_f1': client_data['macro_f1'].mean(),
                'imbalance_ratio': client_data['imbalance_ratio'].mean(),
                'num_epochs': len(client_data)
            }
        
        return client_performance
    
    def plot_performance_trends(self, save_path=None, phase='test'):
        """Plot performance trends over epochs"""
        if phase not in self.results_history or not self.results_history[phase]:
            print(f"No results found for phase: {phase}")
            return
        
        results = self.results_history[phase]
        df = pd.DataFrame(results)
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # Balanced Accuracy
        if 'epoch' in df.columns and 'balanced_accuracy' in df.columns:
            for client_id in df['client_id'].unique():
                client_data = df[df['client_id'] == client_id]
                axes[0, 0].plot(client_data['epoch'], client_data['balanced_accuracy'], 
                               label=f'Client {client_id}', marker='o')
            axes[0, 0].set_title('Balanced Accuracy Over Epochs')
            axes[0, 0].set_xlabel('Epoch')
            axes[0, 0].set_ylabel('Balanced Accuracy')
            axes[0, 0].legend()
            axes[0, 0].grid(True)
        
        # Macro F1
        if 'epoch' in df.columns and 'macro_f1' in df.columns:
            for client_id in df['client_id'].unique():
                client_data = df[df['client_id'] == client_id]
                axes[0, 1].plot(client_data['epoch'], client_data['macro_f1'], 
                               label=f'Client {client_id}', marker='s')
            axes[0, 1].set_title('Macro F1 Over Epochs')
            axes[0, 1].set_xlabel('Epoch')
            axes[0, 1].set_ylabel('Macro F1')
            axes[0, 1].legend()
            axes[0, 1].grid(True)
        
        # Per-class F1
        if 'epoch' in df.columns:
            for i in range(self.num_classes):
                f1_col = f'f1_class_{i}'
                if f1_col in df.columns:
                    for client_id in df['client_id'].unique():
                        client_data = df[df['client_id'] == client_id]
                        axes[1, 0].plot(client_data['epoch'], client_data[f1_col], 
                                       label=f'Client {client_id} - Class {i}', 
                                       marker='^', linestyle='--' if i > 0 else '-')
            axes[1, 0].set_title('Per-Class F1 Over Epochs')
            axes[1, 0].set_xlabel('Epoch')
            axes[1, 0].set_ylabel('F1 Score')
            axes[1, 0].legend()
            axes[1, 0].grid(True)
        
        # Imbalance Ratio
        if 'epoch' in df.columns and 'imbalance_ratio' in df.columns:
            for client_id in df['client_id'].unique():
                client_data = df[df['client_id'] == client_id]
                axes[1, 1].plot(client_data['epoch'], client_data['imbalance_ratio'], 
                               label=f'Client {client_id}', marker='d')
            axes[1, 1].set_title('Class Imbalance Ratio Over Epochs')
            axes[1, 1].set_xlabel('Epoch')
            axes[1, 1].set_ylabel('Imbalance Ratio')
            axes[1, 1].legend()
            axes[1, 1].grid(True)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
    
    def plot_confusion_matrices(self, y_true, y_pred, save_path=None, 
                               client_id=None, epoch=None):
        """Plot confusion matrices"""
        if isinstance(y_true, torch.Tensor):
            y_true = y_true.cpu().numpy()
        if isinstance(y_pred, torch.Tensor):
            y_pred = y_pred.cpu().numpy()
        
        cm = confusion_matrix(y_true, y_pred)
        
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                   xticklabels=self.class_names,
                   yticklabels=self.class_names)
        plt.title(f'Confusion Matrix - Client {client_id} - Epoch {epoch}')
        plt.xlabel('Predicted')
        plt.ylabel('Actual')
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
    
    def plot_class_distribution(self, y_true, save_path=None, client_id=None):
        """Plot class distribution"""
        if isinstance(y_true, torch.Tensor):
            y_true = y_true.cpu().numpy()
        
        class_counts = Counter(y_true)
        classes = list(range(self.num_classes))
        counts = [class_counts.get(i, 0) for i in classes]
        
        plt.figure(figsize=(10, 6))
        bars = plt.bar(classes, counts, color=['skyblue', 'lightcoral', 'lightgreen', 'gold', 'plum'][:self.num_classes])
        plt.xlabel('Class')
        plt.ylabel('Count')
        plt.title(f'Class Distribution - Client {client_id}')
        plt.xticks(classes, self.class_names)
        
        # Add count labels on bars
        for bar, count in zip(bars, counts):
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1,
                    str(count), ha='center', va='bottom')
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
    
    def generate_report(self, save_path=None):
        """Generate comprehensive evaluation report"""
        report = []
        report.append("=" * 60)
        report.append("CLASS IMBALANCE EXPERIMENT EVALUATION REPORT")
        report.append("=" * 60)
        
        for phase in ['train', 'test']:
            if phase in self.results_history and self.results_history[phase]:
                report.append(f"\n{phase.upper()} PHASE RESULTS:")
                report.append("-" * 40)
                
                summary = self.get_summary_statistics(phase)
                for metric, value in summary.items():
                    report.append(f"{metric}: {value:.4f}")
                
                client_perf = self.get_client_performance(phase)
                if client_perf:
                    report.append(f"\nClient Performance ({phase}):")
                    for client_id, perf in client_perf.items():
                        report.append(f"  Client {client_id}:")
                        for metric, value in perf.items():
                            report.append(f"    {metric}: {value:.4f}")
        
        report_text = "\n".join(report)
        
        if save_path:
            with open(save_path, 'w') as f:
                f.write(report_text)
        
        print(report_text)
        return report_text
    
    def compare_experiments(self, other_evaluator, experiment_names=['Baseline', 'Improved']):
        """Compare results with another experiment"""
        comparison = {}
        
        for phase in ['train', 'test']:
            if phase in self.results_history and phase in other_evaluator.results_history:
                baseline_summary = self.get_summary_statistics(phase)
                improved_summary = other_evaluator.get_summary_statistics(phase)
                
                comparison[phase] = {}
                for metric in baseline_summary:
                    if metric in improved_summary:
                        baseline_val = baseline_summary[metric]
                        improved_val = improved_summary[metric]
                        improvement = improved_val - baseline_val
                        improvement_pct = (improvement / baseline_val * 100) if baseline_val != 0 else 0
                        
                        comparison[phase][metric] = {
                            'baseline': baseline_val,
                            'improved': improved_val,
                            'improvement': improvement,
                            'improvement_pct': improvement_pct
                        }
        
        return comparison


class FairnessEvaluator:
    """
    Evaluator for fairness metrics across different groups (FST types)
    """
    
    def __init__(self, fst_config=None):
        self.fst_config = fst_config
        self.fairness_results = defaultdict(list)
    
    def evaluate_fairness(self, y_true, y_pred, fst_labels, client_id=None, epoch=None):
        """Evaluate fairness metrics across FST groups"""
        if isinstance(y_true, torch.Tensor):
            y_true = y_true.cpu().numpy()
        if isinstance(y_pred, torch.Tensor):
            y_pred = y_pred.cpu().numpy()
        if isinstance(fst_labels, torch.Tensor):
            fst_labels = fst_labels.cpu().numpy()
        
        fairness_metrics = {}
        
        # Calculate metrics per FST group
        unique_fsts = np.unique(fst_labels)
        fst_metrics = {}
        
        for fst in unique_fsts:
            fst_mask = fst_labels == fst
            if np.sum(fst_mask) == 0:
                continue
            
            fst_y_true = y_true[fst_mask]
            fst_y_pred = y_pred[fst_mask]
            
            fst_metrics[fst] = {
                'accuracy': (fst_y_true == fst_y_pred).mean(),
                'balanced_accuracy': balanced_accuracy_score(fst_y_true, fst_y_pred),
                'macro_f1': f1_score(fst_y_true, fst_y_pred, average='macro', zero_division=0)
            }
        
        # Calculate fairness metrics
        if len(fst_metrics) > 1:
            accuracies = [metrics['accuracy'] for metrics in fst_metrics.values()]
            f1_scores = [metrics['macro_f1'] for metrics in fst_metrics.values()]
            
            fairness_metrics['accuracy_std'] = np.std(accuracies)
            fairness_metrics['accuracy_range'] = np.max(accuracies) - np.min(accuracies)
            fairness_metrics['f1_std'] = np.std(f1_scores)
            fairness_metrics['f1_range'] = np.max(f1_scores) - np.min(f1_scores)
            
            # Equalized odds approximation
            fairness_metrics['equalized_odds_score'] = 1 - fairness_metrics['accuracy_std']
        
        fairness_metrics['fst_metrics'] = fst_metrics
        fairness_metrics['client_id'] = client_id
        fairness_metrics['epoch'] = epoch
        
        self.fairness_results['fairness'].append(fairness_metrics)
        
        return fairness_metrics


def create_evaluator(num_classes=2, class_names=None, fst_config=None):
    """Factory function to create evaluators"""
    return ImbalanceEvaluator(class_names=class_names, num_classes=num_classes)


# Predefined evaluation configurations
EVALUATION_CONFIGS = {
    'basic': {
        'metrics': ['balanced_accuracy', 'macro_f1', 'micro_f1'],
        'plots': ['performance_trends']
    },
    'comprehensive': {
        'metrics': ['balanced_accuracy', 'macro_f1', 'micro_f1', 'weighted_f1', 'roc_auc'],
        'plots': ['performance_trends', 'confusion_matrices', 'class_distribution']
    },
    'fairness': {
        'metrics': ['balanced_accuracy', 'macro_f1', 'fairness_metrics'],
        'plots': ['performance_trends', 'fairness_plots']
    }
}
