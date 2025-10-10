"""
Data sampling strategies for handling class imbalance in FeSViBS
"""

import torch
import numpy as np
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from collections import Counter
import random
from typing import List, Tuple, Dict, Optional


class ImbalancedDataLoader:
    """
    Custom DataLoader that handles class imbalance through various sampling strategies
    """
    
    def __init__(self, dataset, batch_size, sampling_strategy='none', 
                 minority_ratio=0.5, random_state=42):
        self.dataset = dataset
        self.batch_size = batch_size
        self.sampling_strategy = sampling_strategy
        self.minority_ratio = minority_ratio
        self.random_state = random_state
        
        # Set random seed
        random.seed(random_state)
        np.random.seed(random_state)
        
    def get_class_distribution(self):
        """Get class distribution from dataset"""
        if hasattr(self.dataset, 'targets'):
            labels = self.dataset.targets
        else:
            # Extract labels from dataset
            labels = []
            # Check if dataset is a DataLoader or Dataset
            if hasattr(self.dataset, 'dataset'):
                # It's a DataLoader, access the underlying dataset
                dataset = self.dataset.dataset
            else:
                # It's a Dataset
                dataset = self.dataset
                
            for i in range(len(dataset)):
                _, label = dataset[i]
                labels.append(label)
        
        return Counter(labels)
    
    def create_weighted_sampler(self):
        """Create weighted random sampler for balanced sampling"""
        class_counts = self.get_class_distribution()
        total_samples = sum(class_counts.values())
        
        # Calculate weights (inverse frequency)
        class_weights = {}
        for class_id, count in class_counts.items():
            class_weights[class_id] = total_samples / (len(class_counts) * count)
        
        # Create sample weights
        sample_weights = []
        # Check if dataset is a DataLoader or Dataset
        if hasattr(self.dataset, 'dataset'):
            # It's a DataLoader, access the underlying dataset
            dataset = self.dataset.dataset
        else:
            # It's a Dataset
            dataset = self.dataset
            
        for i in range(len(dataset)):
            _, label = dataset[i]
            sample_weights.append(class_weights[label])
        
        return WeightedRandomSampler(
            weights=sample_weights,
            num_samples=len(sample_weights),
            replacement=True
        )
    
    def create_balanced_batch_sampler(self):
        """Create batch sampler that ensures balanced batches"""
        class_counts = self.get_class_distribution()
        classes = list(class_counts.keys())
        
        # Group samples by class
        class_samples = {cls: [] for cls in classes}
        # Check if dataset is a DataLoader or Dataset
        if hasattr(self.dataset, 'dataset'):
            # It's a DataLoader, access the underlying dataset
            dataset = self.dataset.dataset
        else:
            # It's a Dataset
            dataset = self.dataset
            
        for i in range(len(dataset)):
            _, label = dataset[i]
            class_samples[label].append(i)
        
        # Calculate samples per class per batch
        samples_per_class = max(1, self.batch_size // len(classes))
        
        batches = []
        max_batches = len(self.dataset) // self.batch_size
        
        for batch_idx in range(max_batches):
            batch = []
            for cls in classes:
                # Sample from this class
                cls_samples = random.choices(
                    class_samples[cls], 
                    k=min(samples_per_class, len(class_samples[cls]))
                )
                batch.extend(cls_samples)
            
            # Fill remaining slots randomly if needed
            while len(batch) < self.batch_size:
                random_class = random.choice(classes)
                random_sample = random.choice(class_samples[random_class])
                batch.append(random_sample)
            
            batches.append(batch[:self.batch_size])
        
        return batches
    
    def get_dataloader(self, shuffle=True, num_workers=4, drop_last=True):
        """Get DataLoader with appropriate sampling strategy"""
        if self.sampling_strategy == 'weighted':
            sampler = self.create_weighted_sampler()
            return DataLoader(
                self.dataset,
                batch_size=self.batch_size,
                sampler=sampler,
                num_workers=num_workers,
                drop_last=drop_last
            )
        elif self.sampling_strategy == 'balanced_batch':
            batch_sampler = self.create_balanced_batch_sampler()
            return DataLoader(
                self.dataset,
                batch_sampler=batch_sampler,
                num_workers=num_workers
            )
        elif self.sampling_strategy in ['smote', 'adasyn']:
            # Apply synthetic oversampling
            synthetic_oversampler = SyntheticOversampling(
                method=self.sampling_strategy, 
                random_state=self.random_state
            )
            
            if self.sampling_strategy == 'smote':
                resampled_dataset = synthetic_oversampler.apply_smote_to_client(self.dataset)
            else:  # adasyn
                resampled_dataset = synthetic_oversampler.apply_adasyn_to_client(self.dataset)
            
            return DataLoader(
                resampled_dataset,
                batch_size=self.batch_size,
                shuffle=shuffle,
                num_workers=num_workers,
                drop_last=drop_last
            )
        else:  # 'none' or other
            return DataLoader(
                self.dataset,
                batch_size=self.batch_size,
                shuffle=shuffle,
                num_workers=num_workers,
                drop_last=drop_last
            )


class FederatedSampler:
    """
    Sampling strategies specifically for federated learning scenarios
    """
    
    def __init__(self, client_datasets, sampling_strategy='none', 
                 global_balance=True, random_state=42):
        self.client_datasets = client_datasets
        self.sampling_strategy = sampling_strategy
        self.global_balance = global_balance
        self.random_state = random_state
        
        random.seed(random_state)
        np.random.seed(random_state)
    
    def get_global_class_distribution(self):
        """Get global class distribution across all clients"""
        global_counts = Counter()
        for client_dataset in self.client_datasets:
            client_counts = self._get_dataset_class_distribution(client_dataset)
            global_counts.update(client_counts)
        return global_counts
    
    def _get_dataset_class_distribution(self, dataset):
        """Get class distribution for a single dataset"""
        if hasattr(dataset, 'targets'):
            labels = dataset.targets
        else:
            labels = []
            # Check if dataset is a DataLoader or Dataset
            if hasattr(dataset, 'dataset'):
                # It's a DataLoader, access the underlying dataset
                actual_dataset = dataset.dataset
            else:
                # It's a Dataset
                actual_dataset = dataset
                
            for i in range(len(actual_dataset)):
                _, label = actual_dataset[i]
                labels.append(label)
        return Counter(labels)
    
    def create_client_aware_samplers(self):
        """Create samplers that consider both local and global class distributions"""
        global_dist = self.get_global_class_distribution()
        client_samplers = []
        
        for client_dataset in self.client_datasets:
            local_dist = self._get_dataset_class_distribution(client_dataset)
            
            if self.sampling_strategy == 'global_balanced':
                # Use global class weights for all clients
                total_samples = sum(global_dist.values())
                class_weights = {}
                for class_id, count in global_dist.items():
                    class_weights[class_id] = total_samples / (len(global_dist) * count)
            else:
                # Use local class weights
                total_samples = sum(local_dist.values())
                class_weights = {}
                for class_id, count in local_dist.items():
                    class_weights[class_id] = total_samples / (len(local_dist) * count)
            
            # Create sample weights for this client
            sample_weights = []
            # Check if dataset is a DataLoader or Dataset
            if hasattr(client_dataset, 'dataset'):
                # It's a DataLoader, access the underlying dataset
                actual_dataset = client_dataset.dataset
            else:
                # It's a Dataset
                actual_dataset = client_dataset
                
            for i in range(len(actual_dataset)):
                _, label = actual_dataset[i]
                sample_weights.append(class_weights.get(label, 1.0))
            
            sampler = WeightedRandomSampler(
                weights=sample_weights,
                num_samples=len(sample_weights),
                replacement=True
            )
            client_samplers.append(sampler)
        
        return client_samplers
    
    def create_stratified_client_selection(self, num_clients_to_select):
        """Select clients based on class distribution diversity"""
        client_dists = []
        for i, client_dataset in enumerate(self.client_datasets):
            dist = self._get_dataset_class_distribution(client_dataset)
            client_dists.append((i, dist))
        
        # Calculate diversity score for each client
        diversity_scores = []
        for client_id, dist in client_dists:
            # Higher diversity = more balanced distribution
            total = sum(dist.values())
            if total == 0:
                diversity_scores.append((client_id, 0))
                continue
            
            # Calculate entropy as diversity measure
            entropy = 0
            for count in dist.values():
                p = count / total
                if p > 0:
                    entropy -= p * np.log2(p)
            diversity_scores.append((client_id, entropy))
        
        # Sort by diversity score and select top clients
        diversity_scores.sort(key=lambda x: x[1], reverse=True)
        selected_clients = [client_id for client_id, _ in diversity_scores[:num_clients_to_select]]
        
        return selected_clients


class SyntheticOversampling:
    """
    Synthetic oversampling techniques (SMOTE, ADASYN) for federated learning
    """
    
    def __init__(self, method='smote', random_state=42):
        self.method = method
        self.random_state = random_state
        
    def apply_smote_to_client(self, client_dataset, target_ratio=0.5):
        """Apply SMOTE to a single client's dataset"""
        try:
            from imblearn.over_sampling import SMOTE
        except ImportError:
            print("imblearn not available. Using intelligent random oversampling instead.")
            return self._intelligent_random_oversample_client(client_dataset, target_ratio)
        
        # Extract features and labels with tensor flattening
        features, labels = self._extract_features_labels_flattened(client_dataset)
        
        if len(np.unique(labels)) < 2:
            return client_dataset  # Can't apply SMOTE with only one class
        
        # Apply SMOTE
        smote = SMOTE(random_state=self.random_state)
        features_resampled, labels_resampled = smote.fit_resample(features, labels)
        
        # Create new dataset with resampled data
        return self._create_dataset_from_flattened_features_labels(features_resampled, labels_resampled, client_dataset)
    
    def apply_adasyn_to_client(self, client_dataset, target_ratio=0.5):
        """Apply ADASYN to a single client's dataset"""
        try:
            from imblearn.over_sampling import ADASYN
        except ImportError:
            print("imblearn not available. Using intelligent random oversampling instead.")
            return self._intelligent_random_oversample_client(client_dataset, target_ratio)
        
        # Extract features and labels with tensor flattening
        features, labels = self._extract_features_labels_flattened(client_dataset)
        
        if len(np.unique(labels)) < 2:
            return client_dataset
        
        # Apply ADASYN
        adasyn = ADASYN(random_state=self.random_state)
        features_resampled, labels_resampled = adasyn.fit_resample(features, labels)
        
        # Create new dataset with resampled data
        return self._create_dataset_from_flattened_features_labels(features_resampled, labels_resampled, client_dataset)
    
    def _random_oversample_client(self, client_dataset, target_ratio):
        """Fallback random oversampling"""
        # Get class distribution
        class_counts = Counter()
        for i in range(len(client_dataset)):
            _, label = client_dataset[i]
            class_counts[label] += 1
        
        # Find minority class
        minority_class = min(class_counts, key=class_counts.get)
        minority_count = class_counts[minority_class]
        majority_count = max(class_counts.values())
        
        # Calculate how many samples to add
        target_minority_count = int(majority_count * target_ratio)
        samples_to_add = target_minority_count - minority_count
        
        if samples_to_add <= 0:
            return client_dataset
        
        # Collect minority class samples
        minority_samples = []
        for i in range(len(client_dataset)):
            _, label = client_dataset[i]
            if label == minority_class:
                minority_samples.append(i)
        
        # Randomly sample with replacement
        additional_samples = random.choices(minority_samples, k=samples_to_add)
        
        # Create new dataset
        return self._create_oversampled_dataset(client_dataset, additional_samples)
    
    def _intelligent_random_oversample_client(self, client_dataset, target_ratio=0.5):
        """Intelligent random oversampling that balances all classes"""
        # Get class distribution
        class_counts = Counter()
        for i in range(len(client_dataset)):
            _, label = client_dataset[i]
            class_counts[label] += 1
        
        if len(class_counts) < 2:
            return client_dataset  # Can't balance with only one class
        
        # Find target count (balance to majority class or specified ratio)
        majority_count = max(class_counts.values())
        target_count = int(majority_count * target_ratio)
        
        # Group samples by class
        class_samples = {}
        for i in range(len(client_dataset)):
            _, label = client_dataset[i]
            if label not in class_samples:
                class_samples[label] = []
            class_samples[label].append(i)
        
        # Collect additional samples needed
        additional_samples = []
        for class_label, samples in class_samples.items():
            current_count = len(samples)
            if current_count < target_count:
                samples_needed = target_count - current_count
                # Randomly sample with replacement
                additional_samples.extend(random.choices(samples, k=samples_needed))
        
        if not additional_samples:
            return client_dataset
        
        # Create new dataset
        return self._create_oversampled_dataset(client_dataset, additional_samples)
    
    def _extract_features_labels(self, dataset):
        """Extract features and labels from dataset"""
        features = []
        labels = []
        
        for i in range(len(dataset)):
            feature, label = dataset[i]
            if isinstance(feature, torch.Tensor):
                features.append(feature.numpy())
            else:
                features.append(feature)
            labels.append(label)
        
        return np.array(features), np.array(labels)
    
    def _extract_features_labels_flattened(self, dataset):
        """Extract features and labels from dataset with tensor flattening for SMOTE/ADASYN"""
        features = []
        labels = []
        
        for i in range(len(dataset)):
            feature, label = dataset[i]
            if isinstance(feature, torch.Tensor):
                # Flatten the tensor to 1D for SMOTE/ADASYN
                flattened_feature = feature.flatten().numpy()
            else:
                # If it's already a numpy array, flatten it
                flattened_feature = np.array(feature).flatten()
            features.append(flattened_feature)
            labels.append(label)
        
        return np.array(features), np.array(labels)
    
    def _create_dataset_from_features_labels(self, features, labels, original_dataset):
        """Create new dataset from features and labels"""
        # This is a simplified implementation
        # In practice, you'd need to properly reconstruct the dataset
        class OversampledDataset(Dataset):
            def __init__(self, features, labels):
                self.features = features
                self.labels = labels
            
            def __len__(self):
                return len(self.features)
            
            def __getitem__(self, idx):
                return torch.tensor(self.features[idx]), self.labels[idx]
        
        return OversampledDataset(features, labels)
    
    def _create_dataset_from_flattened_features_labels(self, features, labels, original_dataset):
        """Create new dataset from flattened features and labels, reconstructing original tensor shape"""
        # Get the shape of the original features from the first sample
        original_shape = None
        if len(original_dataset) > 0:
            sample_feature, _ = original_dataset[0]
            if isinstance(sample_feature, torch.Tensor):
                original_shape = sample_feature.shape
            else:
                original_shape = np.array(sample_feature).shape
        
        class SMOTEDataset(Dataset):
            def __init__(self, flattened_features, labels, original_shape):
                self.flattened_features = flattened_features
                self.labels = labels
                self.original_shape = original_shape
            
            def __len__(self):
                return len(self.flattened_features)
            
            def __getitem__(self, idx):
                # Reshape the flattened feature back to original shape
                if self.original_shape is not None:
                    reshaped_feature = torch.tensor(self.flattened_features[idx]).reshape(self.original_shape)
                else:
                    reshaped_feature = torch.tensor(self.flattened_features[idx])
                return reshaped_feature, self.labels[idx]
        
        return SMOTEDataset(features, labels, original_shape)
    
    def _create_oversampled_dataset(self, original_dataset, additional_indices):
        """Create oversampled dataset by duplicating samples"""
        class OversampledDataset(Dataset):
            def __init__(self, original_dataset, additional_indices):
                self.original_dataset = original_dataset
                self.additional_indices = additional_indices
                self.total_length = len(original_dataset) + len(additional_indices)
            
            def __len__(self):
                return self.total_length
            
            def __getitem__(self, idx):
                if idx < len(self.original_dataset):
                    return self.original_dataset[idx]
                else:
                    # Return duplicated sample
                    original_idx = self.additional_indices[idx - len(self.original_dataset)]
                    return self.original_dataset[original_idx]
        
        return OversampledDataset(original_dataset, additional_indices)


def create_balanced_dataloaders(client_datasets, batch_size, sampling_strategy='weighted', 
                               num_workers=4, random_state=42):
    """
    Create balanced dataloaders for all clients
    """
    dataloaders = []
    
    for client_dataset in client_datasets:
        imbalanced_loader = ImbalancedDataLoader(
            client_dataset, 
            batch_size, 
            sampling_strategy=sampling_strategy,
            random_state=random_state
        )
        
        dataloader = imbalanced_loader.get_dataloader(
            shuffle=True, 
            num_workers=num_workers
        )
        dataloaders.append(dataloader)
    
    return dataloaders


# Predefined sampling configurations for experiments
SAMPLING_CONFIGS = {
    'baseline': {
        'strategy': 'none',
        'params': {}
    },
    'weighted_sampling': {
        'strategy': 'weighted',
        'params': {}
    },
    'balanced_batch': {
        'strategy': 'balanced_batch',
        'params': {}
    },
    'smote': {
        'strategy': 'smote',
        'params': {'target_ratio': 0.5}
    },
    'adasyn': {
        'strategy': 'adasyn',
        'params': {'target_ratio': 0.5}
    },
    'random_oversample': {
        'strategy': 'random_oversample',
        'params': {'target_ratio': 0.5}
    }
}
