"""
Fairness metrics for FedCial implementation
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

class FairnessMetrics:
    def __init__(self, num_fst=6, fst_config=None):
        self.num_fst = num_fst
        self.fst_config = fst_config
        self.metrics_history = defaultdict(list)
        self.current_metrics = {}
        
    def calculate_fst_metrics(self, predictions, labels, fst_labels, epoch, client_idx):
        """
        Calculate fairness metrics across FST categories
        
        Args:
            predictions: Model predictions (logits)
            labels: True labels
            fst_labels: FST labels for each sample
            epoch: Current epoch
            client_idx: Client index
        """
        # Ensure all tensors are on the same device
        device = predictions.device
        predictions = predictions.to(device)
        labels = labels.to(device)
        fst_labels = fst_labels.to(device)
        
        # Convert predictions to class predictions
        pred_classes = torch.argmax(predictions, dim=1)
        
        # Calculate accuracy for each FST
        fst_accuracies = {}
        fst_counts = {}
        
        for fst in range(self.num_fst):
            mask = fst_labels == fst
            if mask.sum() > 0:
                fst_pred = pred_classes[mask]
                fst_true = labels[mask]
                accuracy = (fst_pred == fst_true).float().mean().item()
                fst_accuracies[f'fst_{fst}_accuracy'] = accuracy
                fst_counts[f'fst_{fst}_count'] = mask.sum().item()
            else:
                fst_accuracies[f'fst_{fst}_accuracy'] = 0.0
                fst_counts[f'fst_{fst}_count'] = 0
        
        # Calculate fairness metrics
        fairness_metrics = self._calculate_fairness_metrics(fst_accuracies, fst_counts)
        
        # Store metrics
        self.current_metrics = {
            'epoch': epoch,
            'client_idx': client_idx,
            **fst_accuracies,
            **fst_counts,
            **fairness_metrics
        }
        
        # Add to history
        for key, value in self.current_metrics.items():
            self.metrics_history[key].append(value)
        
        return self.current_metrics
    
    def _calculate_fairness_metrics(self, fst_accuracies, fst_counts):
        """
        Calculate various fairness metrics
        """
        metrics = {}
        
        # Get accuracies for FSTs that have samples
        valid_accuracies = []
        for fst in range(self.num_fst):
            if fst_counts[f'fst_{fst}_count'] > 0:
                valid_accuracies.append(fst_accuracies[f'fst_{fst}_accuracy'])
        
        if len(valid_accuracies) > 1:
            # Accuracy gap (max - min)
            metrics['accuracy_gap'] = max(valid_accuracies) - min(valid_accuracies)
            
            # Standard deviation of accuracies
            metrics['accuracy_std'] = np.std(valid_accuracies)
            
            # Coefficient of variation
            mean_accuracy = np.mean(valid_accuracies)
            metrics['accuracy_cv'] = metrics['accuracy_std'] / mean_accuracy if mean_accuracy > 0 else 0
            
            # Demographic parity (difference in prediction rates)
            # This would need prediction probabilities, simplified here
            metrics['demographic_parity_gap'] = metrics['accuracy_gap']  # Simplified
            
        else:
            metrics['accuracy_gap'] = 0.0
            metrics['accuracy_std'] = 0.0
            metrics['accuracy_cv'] = 0.0
            metrics['demographic_parity_gap'] = 0.0
        
        # Overall accuracy
        total_correct = sum(fst_accuracies[f'fst_{fst}_accuracy'] * fst_counts[f'fst_{fst}_count'] 
                          for fst in range(self.num_fst))
        total_samples = sum(fst_counts[f'fst_{fst}_count'] for fst in range(self.num_fst))
        metrics['overall_accuracy'] = total_correct / total_samples if total_samples > 0 else 0.0
        
        return metrics
    
    def get_fairness_summary(self):
        """
        Get summary of fairness metrics
        """
        if not self.metrics_history:
            return "No metrics available"
        
        latest_metrics = {key: values[-1] for key, values in self.metrics_history.items() 
                         if values}
        
        summary = f"""
=== FAIRNESS METRICS SUMMARY ===
Overall Accuracy: {latest_metrics.get('overall_accuracy', 0):.3f}
Accuracy Gap (Max-Min): {latest_metrics.get('accuracy_gap', 0):.3f}
Accuracy Std Dev: {latest_metrics.get('accuracy_std', 0):.3f}
Accuracy CV: {latest_metrics.get('accuracy_cv', 0):.3f}

FST-Specific Accuracies:
"""
        
        for fst in range(self.num_fst):
            accuracy = latest_metrics.get(f'fst_{fst}_accuracy', 0)
            count = latest_metrics.get(f'fst_{fst}_count', 0)
            summary += f"  FST {fst}: {accuracy:.3f} (n={count})\n"
        
        return summary
    
    def plot_fairness_trends(self, save_path=None):
        """
        Plot fairness metrics over time
        """
        if not self.metrics_history:
            print("No metrics to plot")
            return
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # Plot 1: FST Accuracies over time
        ax1 = axes[0, 0]
        for fst in range(self.num_fst):
            if f'fst_{fst}_accuracy' in self.metrics_history:
                epochs = self.metrics_history['epoch']
                accuracies = self.metrics_history[f'fst_{fst}_accuracy']
                ax1.plot(epochs, accuracies, label=f'FST {fst}', marker='o')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Accuracy')
        ax1.set_title('FST Accuracy Trends')
        ax1.legend()
        ax1.grid(True)
        
        # Plot 2: Accuracy Gap over time
        ax2 = axes[0, 1]
        if 'accuracy_gap' in self.metrics_history:
            epochs = self.metrics_history['epoch']
            gaps = self.metrics_history['accuracy_gap']
            ax2.plot(epochs, gaps, 'r-', marker='s', label='Accuracy Gap')
            ax2.set_xlabel('Epoch')
            ax2.set_ylabel('Accuracy Gap')
            ax2.set_title('Fairness Gap Over Time')
            ax2.legend()
            ax2.grid(True)
        
        # Plot 3: Overall accuracy
        ax3 = axes[1, 0]
        if 'overall_accuracy' in self.metrics_history:
            epochs = self.metrics_history['epoch']
            overall_acc = self.metrics_history['overall_accuracy']
            ax3.plot(epochs, overall_acc, 'g-', marker='^', label='Overall Accuracy')
            ax3.set_xlabel('Epoch')
            ax3.set_ylabel('Accuracy')
            ax3.set_title('Overall Accuracy Trend')
            ax3.legend()
            ax3.grid(True)
        
        # Plot 4: FST Distribution (latest epoch)
        ax4 = axes[1, 1]
        fst_counts = []
        for fst in range(self.num_fst):
            if f'fst_{fst}_count' in self.metrics_history:
                count = self.metrics_history[f'fst_{fst}_count'][-1]
                fst_counts.append(count)
            else:
                fst_counts.append(0)
        
        ax4.bar(range(self.num_fst), fst_counts)
        ax4.set_xlabel('FST Type')
        ax4.set_ylabel('Sample Count')
        ax4.set_title('FST Distribution (Latest Epoch)')
        ax4.set_xticks(range(self.num_fst))
        ax4.set_xticklabels([f'FST {i}' for i in range(self.num_fst)])
        
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
    
    def save_metrics(self, filepath):
        """
        Save metrics to file
        """
        import pickle
        with open(filepath, 'wb') as f:
            pickle.dump(dict(self.metrics_history), f)
        print(f"Metrics saved to {filepath}")
    
    def load_metrics(self, filepath):
        """
        Load metrics from file
        """
        import pickle
        with open(filepath, 'rb') as f:
            loaded_metrics = pickle.load(f)
        self.metrics_history = defaultdict(list, loaded_metrics)
        print(f"Metrics loaded from {filepath}")


def create_fst_labels_from_transformations(transformations, device):
    """
    Create FST labels from transformation information
    
    Args:
        transformations: List of transformation types (FST indices)
        device: Device to place tensors on
        
    Returns:
        torch.Tensor: FST labels
    """
    return torch.tensor(transformations, dtype=torch.long).to(device)


# Example usage
if __name__ == "__main__":
    # Create sample data
    fairness_metrics = FairnessMetrics()
    
    # Simulate some data
    predictions = torch.randn(100, 7)  # 7 classes
    labels = torch.randint(0, 7, (100,))
    fst_labels = torch.randint(0, 6, (100,))
    
    # Calculate metrics
    metrics = fairness_metrics.calculate_fst_metrics(predictions, labels, fst_labels, 0, 0)
    print(fairness_metrics.get_fairness_summary())
