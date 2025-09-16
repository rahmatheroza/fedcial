"""
Data-driven Fitzpatrick Skin Type (FST) assignment for FedCial
This module provides an alternative to hardcoded client-to-FST mapping
"""

import torch
import numpy as np
import cv2
from sklearn.cluster import KMeans
from collections import Counter
import matplotlib.pyplot as plt

class DataDrivenFSTAssignment:
    def __init__(self, num_clients, device):
        self.num_clients = num_clients
        self.device = device
        self.client_fst_mapping = {}
        self.client_skin_distributions = {}
        
    def analyze_client_skin_tones(self, client_dataloader):
        """
        Analyze the actual skin tone distribution in a client's data
        
        Args:
            client_dataloader: DataLoader for a specific client
            
        Returns:
            dict: FST distribution for this client
        """
        skin_tone_samples = []
        
        for batch_idx, (images, labels) in enumerate(client_dataloader):
            # Sample only first few batches to avoid memory issues
            if batch_idx > 10:  # Limit to 10 batches for efficiency
                break
                
            for img in images:
                # Extract skin regions and analyze LAB values
                skin_lab = self.extract_skin_lab_values(img)
                if skin_lab is not None:
                    skin_tone_samples.append(skin_lab)
        
        if not skin_tone_samples:
            return self.get_default_fst_distribution()
            
        # Map LAB values to closest FST
        fst_distribution = self.map_lab_to_fst_distribution(skin_tone_samples)
        return fst_distribution
    
    def extract_skin_lab_values(self, image_tensor):
        """
        Extract LAB values from skin regions in an image
        
        Args:
            image_tensor: Tensor of shape (C, H, W)
            
        Returns:
            list: LAB values of skin pixels
        """
        try:
            # Convert tensor to numpy
            img_np = image_tensor.permute(1, 2, 0).cpu().numpy()
            img_np = (img_np * 255).astype(np.uint8)
            
            # Convert RGB to HSV for skin detection
            hsv = cv2.cvtColor(img_np, cv2.COLOR_RGB2HSV)
            
            # Define skin color range in HSV
            lower_skin = np.array([0, 20, 70], dtype=np.uint8)
            upper_skin = np.array([20, 255, 255], dtype=np.uint8)
            
            # Create skin mask
            skin_mask = cv2.inRange(hsv, lower_skin, upper_skin)
            
            # Refine mask with morphological operations
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
            skin_mask = cv2.morphologyEx(skin_mask, cv2.MORPH_CLOSE, kernel, iterations=2)
            
            # Check if we found skin pixels
            if np.sum(skin_mask) < 100:  # Too few skin pixels
                return None
                
            # Convert to LAB color space
            lab_img = cv2.cvtColor(img_np, cv2.COLOR_RGB2LAB)
            
            # Extract LAB values from skin regions
            skin_pixels = lab_img[skin_mask > 0]
            
            if len(skin_pixels) == 0:
                return None
                
            # Return mean LAB values
            return np.mean(skin_pixels, axis=0)
            
        except Exception as e:
            print(f"Error extracting skin LAB values: {e}")
            return None
    
    def map_lab_to_fst_distribution(self, skin_lab_samples):
        """
        Map LAB values to FST distribution
        
        Args:
            skin_lab_samples: List of LAB values
            
        Returns:
            dict: Distribution of FST types
        """
        # Standard FST LAB values (from your current mapping)
        fst_lab_values = {
            0: (234, 130, 136),  # FST I-II
            1: (217, 133, 138),  # FST II-III
            2: (199, 136, 143),  # FST III-IV
            3: (179, 143, 153),  # FST IV-V
            4: (160, 148, 163),  # FST V-VI
            5: (140, 153, 173)   # FST VI
        }
        
        # Convert to numpy arrays for distance calculation
        fst_centers = np.array(list(fst_lab_values.values()))
        
        # Assign each sample to closest FST
        fst_assignments = []
        for lab_sample in skin_lab_samples:
            distances = np.linalg.norm(fst_centers - lab_sample, axis=1)
            closest_fst = np.argmin(distances)
            fst_assignments.append(closest_fst)
        
        # Calculate distribution
        fst_counts = Counter(fst_assignments)
        total_samples = len(fst_assignments)
        
        distribution = {}
        for fst in range(6):
            distribution[fst] = fst_counts.get(fst, 0) / total_samples
            
        return distribution
    
    def assign_clients_to_fst(self, client_dataloaders):
        """
        Assign FST to clients based on their actual data distribution
        
        Args:
            client_dataloaders: List of DataLoaders for each client
            
        Returns:
            dict: Mapping of client_idx to primary FST
        """
        client_fst_mapping = {}
        
        for client_idx, dataloader in enumerate(client_dataloaders):
            # Analyze this client's skin tone distribution
            fst_distribution = self.analyze_client_skin_tones(dataloader)
            self.client_skin_distributions[client_idx] = fst_distribution
            
            # Assign primary FST (most common in this client)
            primary_fst = max(fst_distribution, key=fst_distribution.get)
            client_fst_mapping[client_idx] = primary_fst
            
            print(f"Client {client_idx}: Primary FST = {primary_fst}, Distribution = {fst_distribution}")
        
        self.client_fst_mapping = client_fst_mapping
        return client_fst_mapping
    
    def get_transformation_strategy(self, client_idx):
        """
        Get skin tone transformation strategy for a client based on their data
        
        Args:
            client_idx: Index of the client
            
        Returns:
            tuple: (source_fst, target_fst_range) for transformation
        """
        if client_idx not in self.client_fst_mapping:
            return self.get_default_transformation(client_idx)
            
        primary_fst = self.client_fst_mapping[client_idx]
        distribution = self.client_skin_distributions[client_idx]
        
        # Strategy 1: Transform to underrepresented FST
        underrepresented_fsts = [fst for fst, prob in distribution.items() if prob < 0.1]
        
        if underrepresented_fsts:
            target_fst = np.random.choice(underrepresented_fsts)
        else:
            # Strategy 2: Transform to opposite end of spectrum
            if primary_fst <= 2:  # Light to dark
                target_fst = np.random.choice([4, 5])
            else:  # Dark to light
                target_fst = np.random.choice([0, 1])
        
        return primary_fst, target_fst
    
    def get_default_fst_distribution(self):
        """Return default uniform FST distribution"""
        return {i: 1.0/6 for i in range(6)}
    
    def get_default_transformation(self, client_idx):
        """Fallback to original hardcoded logic"""
        if self.num_clients == 3:
            if client_idx == 0:
                return 0, np.random.choice([4, 5])
            elif client_idx == 1:
                return 2, np.random.choice([0, 5])
            else:
                return 4, np.random.choice([0, 1])
        else:
            return client_idx, (client_idx + 3) % 6
    
    def visualize_client_distributions(self, save_path=None):
        """
        Visualize FST distributions across clients
        
        Args:
            save_path: Path to save the visualization
        """
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        axes = axes.flatten()
        
        for client_idx in range(self.num_clients):
            if client_idx in self.client_skin_distributions:
                distribution = self.client_skin_distributions[client_idx]
                fsts = list(distribution.keys())
                probs = list(distribution.values())
                
                axes[client_idx].bar(fsts, probs)
                axes[client_idx].set_title(f'Client {client_idx} FST Distribution')
                axes[client_idx].set_xlabel('FST Type')
                axes[client_idx].set_ylabel('Probability')
                axes[client_idx].set_ylim(0, 1)
        
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path)
        plt.show()
    
    def calculate_diversity_score(self, client_idx):
        """
        Calculate skin tone diversity score for a client
        
        Args:
            client_idx: Index of the client
            
        Returns:
            float: Diversity score (higher = more diverse)
        """
        if client_idx not in self.client_skin_distributions:
            return 0.0
            
        distribution = self.client_skin_distributions[client_idx]
        probs = list(distribution.values())
        
        # Calculate entropy as diversity measure
        entropy = -sum(p * np.log(p + 1e-10) for p in probs if p > 0)
        max_entropy = np.log(6)  # Maximum possible entropy for 6 categories
        
        return entropy / max_entropy


# Example usage and comparison functions
def compare_approaches():
    """
    Compare hardcoded vs data-driven approaches
    """
    print("=== COMPARISON: Hardcoded vs Data-Driven FST Assignment ===\n")
    
    print("HARDCODED APPROACH:")
    print("✓ Pros:")
    print("  - Simple and fast")
    print("  - Deterministic results")
    print("  - No additional computational overhead")
    print("  - Works well for controlled experiments")
    print("✗ Cons:")
    print("  - Assumes client data matches predefined FST groups")
    print("  - May not reflect real-world client distributions")
    print("  - Rigid transformation strategies")
    print("  - Binary domain classification loses FST granularity")
    
    print("\nDATA-DRIVEN APPROACH:")
    print("✓ Pros:")
    print("  - Adapts to actual client data distribution")
    print("  - More realistic skin tone representation")
    print("  - Flexible transformation strategies")
    print("  - Better fairness across diverse populations")
    print("  - Can handle mixed skin tone populations")
    print("✗ Cons:")
    print("  - Additional computational overhead")
    print("  - Requires data analysis phase")
    print("  - May be less stable across runs")
    print("  - More complex implementation")
    
    print("\nRECOMMENDATION:")
    print("Use DATA-DRIVEN approach when:")
    print("  - Working with real-world medical datasets")
    print("  - Client populations are diverse")
    print("  - Fairness is a primary concern")
    print("  - You have sufficient computational resources")
    
    print("\nUse HARDCODED approach when:")
    print("  - Running controlled experiments")
    print("  - Computational resources are limited")
    print("  - Client populations are known to be FST-segregated")
    print("  - Reproducibility is critical")

if __name__ == "__main__":
    compare_approaches()


