"""
Advanced loss functions for handling class imbalance in FeSViBS
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from sklearn.utils.class_weight import compute_class_weight


class WeightedCrossEntropyLoss(nn.Module):
    """
    CrossEntropyLoss with class weights for handling imbalanced datasets
    """
    
    def __init__(self, class_weights=None, weight_type='balanced', device='cuda'):
        super().__init__()
        self.device = device
        self.class_weights = class_weights
        self.weight_type = weight_type
        
    def compute_weights(self, y_train):
        """Compute class weights based on training labels"""
        if self.weight_type == 'balanced':
            weights = compute_class_weight('balanced', classes=np.unique(y_train), y=y_train)
        elif self.weight_type == 'balanced_subsample':
            weights = compute_class_weight('balanced_subsample', classes=np.unique(y_train), y=y_train)
        else:
            weights = self.class_weights
            
        return torch.FloatTensor(weights)
    
    def forward(self, inputs, targets, y_train=None):
        if y_train is not None:
            weights = self.compute_weights(y_train).to(inputs.device)
            criterion = nn.CrossEntropyLoss(weight=weights)
        else:
            criterion = nn.CrossEntropyLoss(weight=self.class_weights)
        
        return criterion(inputs, targets)


class FocalLoss(nn.Module):
    """
    Focal Loss for addressing class imbalance and hard examples
    Paper: https://arxiv.org/abs/1708.02002
    """
    
    def __init__(self, alpha=1, gamma=2, reduction='mean'):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction
        
    def forward(self, inputs, targets):
        ce_loss = F.cross_entropy(inputs, targets, reduction='none')
        pt = torch.exp(-ce_loss)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * ce_loss
        
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss


class CombinedLoss(nn.Module):
    """
    Combined loss function that can mix different loss types
    """
    
    def __init__(self, loss_types=['ce'], loss_weights=[1.0], **kwargs):
        super().__init__()
        self.loss_types = loss_types
        self.loss_weights = loss_weights
        self.losses = []
        
        for loss_type in loss_types:
            if loss_type == 'ce':
                self.losses.append(nn.CrossEntropyLoss())
            elif loss_type == 'focal':
                self.losses.append(FocalLoss(**kwargs.get('focal_params', {})))
            elif loss_type == 'weighted_ce':
                self.losses.append(WeightedCrossEntropyLoss(**kwargs.get('weighted_ce_params', {})))
            elif loss_type == 'dice':
                self.losses.append(DiceLoss(**kwargs.get('dice_params', {})))
                
    def forward(self, inputs, targets, **kwargs):
        total_loss = 0
        for loss, weight in zip(self.losses, self.loss_weights):
            total_loss += weight * loss(inputs, targets, **kwargs)
        return total_loss


class DiceLoss(nn.Module):
    """
    Dice Loss for segmentation-like tasks
    """
    
    def __init__(self, smooth=1e-5):
        super().__init__()
        self.smooth = smooth
        
    def forward(self, inputs, targets):
        # Convert to probabilities
        inputs = F.softmax(inputs, dim=1)
        
        # One-hot encode targets
        targets_one_hot = F.one_hot(targets, num_classes=inputs.shape[1]).float()
        targets_one_hot = targets_one_hot.permute(0, 3, 1, 2)
        
        # Calculate Dice coefficient
        intersection = (inputs * targets_one_hot).sum(dim=(2, 3))
        union = inputs.sum(dim=(2, 3)) + targets_one_hot.sum(dim=(2, 3))
        
        dice = (2.0 * intersection + self.smooth) / (union + self.smooth)
        dice_loss = 1 - dice.mean()
        
        return dice_loss


class CostSensitiveLoss(nn.Module):
    """
    Cost-sensitive loss function that incorporates misclassification costs
    """
    
    def __init__(self, cost_matrix, device='cuda'):
        super().__init__()
        self.cost_matrix = torch.FloatTensor(cost_matrix).to(device)
        self.device = device
        
    def forward(self, inputs, targets):
        # Get predictions
        predictions = torch.argmax(inputs, dim=1)
        
        # Calculate cost for each sample
        batch_size = targets.size(0)
        total_cost = 0
        
        for i in range(batch_size):
            true_class = targets[i].item()
            pred_class = predictions[i].item()
            cost = self.cost_matrix[true_class, pred_class]
            total_cost += cost
            
        return total_cost / batch_size


class CenterLoss(nn.Module):
    """
    Center Loss for learning discriminative features
    Paper: https://ydwen.github.io/papers/WenECCV16.pdf
    """
    
    def __init__(self, num_classes, feature_dim, lambda_c=1.0):
        super().__init__()
        self.num_classes = num_classes
        self.feature_dim = feature_dim
        self.lambda_c = lambda_c
        self.centers = nn.Parameter(torch.randn(num_classes, feature_dim))
        
    def forward(self, features, targets):
        batch_size = features.size(0)
        centers_batch = self.centers[targets]
        
        # Calculate center loss
        center_loss = F.mse_loss(features, centers_batch)
        
        return self.lambda_c * center_loss


class LabelSmoothingLoss(nn.Module):
    """
    Label Smoothing Cross Entropy Loss
    """
    
    def __init__(self, smoothing=0.1):
        super().__init__()
        self.smoothing = smoothing
        
    def forward(self, inputs, targets):
        log_prob = F.log_softmax(inputs, dim=1)
        weight = inputs.new_ones(inputs.size()) * self.smoothing / (inputs.size(-1) - 1.)
        weight.scatter_(-1, targets.unsqueeze(-1), (1. - self.smoothing))
        loss = (-weight * log_prob).sum(dim=-1).mean()
        
        return loss


def get_loss_function(loss_type, **kwargs):
    """
    Factory function to get loss functions
    """
    if loss_type == 'ce':
        return nn.CrossEntropyLoss()
    elif loss_type == 'weighted_ce':
        return WeightedCrossEntropyLoss(**kwargs)
    elif loss_type == 'focal':
        return FocalLoss(**kwargs)
    elif loss_type == 'combined':
        return CombinedLoss(**kwargs)
    elif loss_type == 'dice':
        return DiceLoss(**kwargs)
    elif loss_type == 'cost_sensitive':
        return CostSensitiveLoss(**kwargs)
    elif loss_type == 'center':
        return CenterLoss(**kwargs)
    elif loss_type == 'label_smoothing':
        return LabelSmoothingLoss(**kwargs)
    else:
        raise ValueError(f"Unknown loss type: {loss_type}")


# Predefined loss configurations for experiments
LOSS_CONFIGS = {
    'baseline': {
        'type': 'ce',
        'params': {}
    },
    'weighted_balanced': {
        'type': 'weighted_ce',
        'params': {'weight_type': 'balanced'}
    },
    'weighted_custom': {
        'type': 'weighted_ce',
        'params': {'class_weights': [1.0, 2.0]}
    },
    'focal_standard': {
        'type': 'focal',
        'params': {'alpha': 1, 'gamma': 2}
    },
    'focal_binary': {
        'type': 'focal',
        'params': {'alpha': 0.25, 'gamma': 2}
    },
    'focal_minority': {
        'type': 'focal',
        'params': {'alpha': 0.75, 'gamma': 2}
    },
    'combined_ce_focal': {
        'type': 'combined',
        'params': {
            'loss_types': ['ce', 'focal'],
            'loss_weights': [0.7, 0.3],
            'focal_params': {'alpha': 0.25, 'gamma': 2}
        }
    },
    'label_smoothing': {
        'type': 'label_smoothing',
        'params': {'smoothing': 0.1}
    }
}
