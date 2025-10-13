#!/usr/bin/env python3
"""
Post-processing personalization for FedCIAL
Fine-tune the best global model on each client (skin type) separately
"""

import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np
import argparse
import copy
from tqdm import tqdm
import pickle
import json

# Import project modules
import models
from dataset import other
from utils import weight_vec
# from comprehensive_fairness_metrics import ComprehensiveFairnessMetrics
from loss_functions import get_loss_function
from data_sampling import create_balanced_dataloaders


class PersonalizedModelTrainer:
    """
    Trainer for fine-tuning global models on individual clients
    """
    
    def __init__(self, args, global_model_path, save_dir):
        self.args = args
        self.global_model_path = global_model_path
        self.save_dir = save_dir
        
        # Create save directory
        os.makedirs(save_dir, exist_ok=True)
        
        # Set device
        self.device = f'cuda:{args.dev_id}' if torch.cuda.is_available() else 'cpu'
        print(f"Using device: {self.device}")
        
        # Load global model
        self.global_model = self._load_global_model()
        
        # Load dataset
        self.client_dataloaders, self.test_dataloaders, self.client_datasets = self._load_dataset()
        
        # Initialize personalized models
        self.personalized_models = {}
        self.personalized_metrics = {}
        
    def _load_global_model(self):
        """Load the best global model from the experiment"""
        print(f"Loading global model from: {self.global_model_path}")
        
        # Load the model state dict
        checkpoint = torch.load(self.global_model_path, map_location=self.device, weights_only=False)
        
        # Create the network architecture
        num_fst = 3 if self.args.num_clients == 3 else 6  # DDI vs Fitzpatrick17k
        
        # Create FeSVBiS network
        fesvibs_network = models.FeSVBiS(
            ViT_name=self.args.model_name,
            num_classes=self.args.num_classes,
            alpha=0,  # Default alpha for personalization
            device=self.device,
            segmentation=False,  # Default segmentation setting
            prop_type='fedcial',  # Default prop_type
            num_clients=self.args.num_clients,
            in_channels=3,
            ViT_pretrained=self.args.pretrained,
            initial_block=1,
            final_block=6,
            resnet_dropout=None,
            DP=self.args.DP,
            mean=0,
            std=0,
            dataset_name=self.args.dataset_name
        ).to(self.device)
        
        # Load the state dict
        if isinstance(checkpoint, dict):
            if 'model_state_dict' in checkpoint:
                fesvibs_network.load_state_dict(checkpoint['model_state_dict'])
                # Load train_chosen_blocks if available
                if 'train_chosen_blocks' in checkpoint:
                    self.train_chosen_blocks = checkpoint['train_chosen_blocks']
                    print(f"Loaded train_chosen_blocks: {self.train_chosen_blocks}")
                else:
                    self.train_chosen_blocks = [6, 2, 5, 4, 6, 3]
                    print(f"Warning: train_chosen_blocks not in checkpoint, using default: {self.train_chosen_blocks}")
            else:
                fesvibs_network.load_state_dict(checkpoint)
                self.train_chosen_blocks = [6, 2, 5, 4, 6, 3]
                print(f"Warning: Old checkpoint format, using default train_chosen_blocks: {self.train_chosen_blocks}")
        else:
            # If checkpoint is a model object, load its state dict
            fesvibs_network.load_state_dict(checkpoint.state_dict())
            self.train_chosen_blocks = [6, 2, 5, 4, 6, 3]
            print(f"Warning: Old checkpoint format (model object), using default train_chosen_blocks: {self.train_chosen_blocks}")
        
        print("✅ Global model loaded successfully")
        return fesvibs_network
    
    def _load_dataset(self):
        """Load the dataset for personalization"""
        print("Loading dataset for personalization...")
        
        # Load the same dataset configuration as the original experiment
        client_dataloaders, test_dataloaders, _, client_datasets, _, _ = other(
            input_size=self.args.input_size,
            batch_size=self.args.batch_size,
            root_dir=self.args.root_dir,
            csv_file_path=self.args.csv_file_path,
            num_workers=self.args.num_workers,
            num_clients=self.args.num_clients,
            noaugmentation=self.args.noaugmentation
        )
        
        # Create dataloaders for each client
        client_dataloaders = []
        for client_dataset in client_datasets:
            dataloader = DataLoader(
                client_dataset,
                batch_size=self.args.batch_size,
                shuffle=True,
                num_workers=self.args.num_workers
            )
            client_dataloaders.append(dataloader)
        
        print(f"✅ Dataset loaded: {len(client_dataloaders)} clients")
        return client_dataloaders, test_dataloaders, client_datasets
    
    def create_personalized_model(self, client_idx):
        """Create a personalized model for a specific client"""
        print(f"Creating personalized model for client {client_idx}")
        
        # Deep copy the global model
        personalized_model = copy.deepcopy(self.global_model)
        
        # Freeze backbone layers (optional - can be configured)
        if self.args.freeze_backbone:
            for param in personalized_model.resnet50_clients[client_idx].parameters():
                param.requires_grad = False
        
        # Only fine-tune the classification head and possibly last few layers
        if self.args.freeze_backbone:
            # Only train the classification head
            trainable_params = list(personalized_model.mlp_clients_tail[client_idx].parameters())
        else:
            # Train the entire client-specific network
            trainable_params = (
                list(personalized_model.resnet50_clients[client_idx].parameters()) +
                list(personalized_model.mlp_clients_tail[client_idx].parameters())
            )
        
        # Create optimizer for personalized model
        optimizer = optim.Adam(trainable_params, lr=self.args.personalization_lr)
        
        return personalized_model, optimizer
    
    def fine_tune_client(self, client_idx, epochs=None):
        """Fine-tune the global model on a specific client's data"""
        if epochs is None:
            epochs = self.args.personalization_epochs
            
        print(f"\n{'='*60}")
        print(f"FINE-TUNING CLIENT {client_idx}")
        print(f"{'='*60}")
        
        # Create personalized model
        personalized_model, optimizer = self.create_personalized_model(client_idx)
        personalized_model.train()
        
        # Get client data
        client_dataloader = self.client_dataloaders[client_idx]
        
        # Loss function
        criterion = nn.CrossEntropyLoss()
        
        # Training loop
        best_loss = float('inf')
        best_model_state = None
        
        for epoch in range(epochs):
            running_loss = 0.0
            correct_predictions = 0
            total_samples = 0
            
            progress_bar = tqdm(client_dataloader, desc=f"Client {client_idx} Epoch {epoch+1}/{epochs}")
            
            for batch_idx, (images, labels) in enumerate(progress_bar):
                images = images.to(self.device)
                labels = labels.to(self.device)
                
                # Ensure labels are in the correct format (long tensor)
                if labels.dim() > 1:
                    labels = labels.squeeze()
                labels = labels.long()
                
                optimizer.zero_grad()
                
                # Forward pass through client-specific network
                with torch.no_grad():
                    # Use the backbone to extract features
                    features = personalized_model.resnet50_clients[client_idx](images)
                
                # Forward pass through classification head
                outputs = personalized_model.mlp_clients_tail[client_idx](features)
                
                # If outputs has more dimensions than expected, take mean across patches
                if outputs.dim() == 3:  # [batch, patches, classes]
                    outputs = outputs.mean(dim=1)  # Average across patches
                
                # Calculate loss
                loss = criterion(outputs, labels)
                
                # Backward pass
                loss.backward()
                optimizer.step()
                
                # Statistics
                running_loss += loss.item()
                _, predicted = torch.max(outputs.data, 1)
                total_samples += labels.size(0)
                correct_predictions += (predicted == labels).sum().item()
                
                # Update progress bar
                accuracy = 100 * correct_predictions / total_samples
                progress_bar.set_postfix({
                    'Loss': f'{loss.item():.4f}',
                    'Acc': f'{accuracy:.2f}%'
                })
            
            # Calculate epoch statistics
            epoch_loss = running_loss / len(client_dataloader)
            epoch_accuracy = 100 * correct_predictions / total_samples
            
            print(f"Client {client_idx} Epoch {epoch+1}: Loss={epoch_loss:.4f}, Accuracy={epoch_accuracy:.2f}%")
            
            # Save best model
            if epoch_loss < best_loss:
                best_loss = epoch_loss
                best_model_state = copy.deepcopy(personalized_model.state_dict())
        
        # Load best model
        personalized_model.load_state_dict(best_model_state)
        personalized_model.eval()
        
        # Store personalized model
        self.personalized_models[client_idx] = personalized_model
        
        print(f"✅ Client {client_idx} fine-tuning completed (Best Loss: {best_loss:.4f})")
        
        return personalized_model
    
    def evaluate_personalized_model(self, client_idx, test_dataloader=None):
        """Evaluate the personalized model on client TEST data"""
        if client_idx not in self.personalized_models:
            print(f"❌ No personalized model found for client {client_idx}")
            return None
        
        personalized_model = self.personalized_models[client_idx]
        personalized_model.eval()
        
        if test_dataloader is None:
            test_dataloader = self.test_dataloaders[client_idx]  # Use TEST data!
        
        all_predictions = []
        all_labels = []
        all_probabilities = []
        
        with torch.no_grad():
            for images, labels in test_dataloader:
                images = images.to(self.device)
                labels = labels.to(self.device).reshape(-1)
                
                # Forward pass
                features = personalized_model.resnet50_clients[client_idx](images)
                outputs = personalized_model.mlp_clients_tail[client_idx](features)
                
                # If outputs has more dimensions than expected, take mean across patches
                if outputs.dim() == 3:  # [batch, patches, classes]
                    outputs = outputs.mean(dim=1)  # Average across patches
                
                probabilities = torch.softmax(outputs, dim=1)
                _, predicted = torch.max(outputs, 1)
                
                all_predictions.extend(predicted.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
                all_probabilities.extend(probabilities.cpu().numpy())
        
        # Convert to numpy arrays
        all_predictions = np.array(all_predictions)
        all_labels = np.array(all_labels)
        all_probabilities = np.array(all_probabilities)
        
        # Calculate metrics
        accuracy = (all_predictions == all_labels).mean()
        
        from sklearn.metrics import balanced_accuracy_score, f1_score
        balanced_acc = balanced_accuracy_score(all_labels, all_predictions)
        f1 = f1_score(all_labels, all_predictions, average='macro')
        
        metrics = {
            'accuracy': accuracy,
            'balanced_accuracy': balanced_acc,
            'f1_score': f1,
            'predictions': all_predictions,
            'labels': all_labels,
            'probabilities': all_probabilities
        }
        
        return metrics
    
    def compare_global_vs_personalized(self):
        """Compare global model vs personalized models"""
        print(f"\n{'='*60}")
        print("COMPARING GLOBAL VS PERSONALIZED MODELS")
        print(f"{'='*60}")
        
        comparison_results = {}
        
        for client_idx in range(self.args.num_clients):
            print(f"\n--- Client {client_idx} Comparison ---")
            
            # Evaluate global model on this client
            global_metrics = self.evaluate_global_model(client_idx)
            
            # Evaluate personalized model on this client
            personalized_metrics = self.evaluate_personalized_model(client_idx)
            
            if global_metrics and personalized_metrics:
                improvement = {
                    'client': client_idx,
                    'global_accuracy': global_metrics['accuracy'],
                    'personalized_accuracy': personalized_metrics['accuracy'],
                    'accuracy_improvement': personalized_metrics['accuracy'] - global_metrics['accuracy'],
                    'global_balanced_accuracy': global_metrics['balanced_accuracy'],
                    'personalized_balanced_accuracy': personalized_metrics['balanced_accuracy'],
                    'balanced_accuracy_improvement': personalized_metrics['balanced_accuracy'] - global_metrics['balanced_accuracy'],
                    'global_f1': global_metrics['f1_score'],
                    'personalized_f1': personalized_metrics['f1_score'],
                    'f1_improvement': personalized_metrics['f1_score'] - global_metrics['f1_score']
                }
                
                comparison_results[client_idx] = improvement
                
                print(f"Global Model      - Acc: {global_metrics['accuracy']:.4f}, BAcc: {global_metrics['balanced_accuracy']:.4f}, F1: {global_metrics['f1_score']:.4f}")
                print(f"Personalized Model - Acc: {personalized_metrics['accuracy']:.4f}, BAcc: {personalized_metrics['balanced_accuracy']:.4f}, F1: {personalized_metrics['f1_score']:.4f}")
                print(f"Improvement       - Acc: {improvement['accuracy_improvement']:+.4f}, BAcc: {improvement['balanced_accuracy_improvement']:+.4f}, F1: {improvement['f1_improvement']:+.4f}")
        
        return comparison_results
    
    def evaluate_global_model(self, client_idx, test_dataloader=None):
        """Evaluate the global model on client TEST data using the correct block"""
        self.global_model.eval()
        
        if test_dataloader is None:
            test_dataloader = self.test_dataloaders[client_idx]  # Use TEST data!
        
        # Use the correct block for this client (from train_chosen_blocks)
        chosen_block = self.train_chosen_blocks[client_idx]
        
        all_predictions = []
        all_labels = []
        all_probabilities = []
        
        with torch.no_grad():
            for images, labels in test_dataloader:
                images = images.to(self.device)
                labels = labels.to(self.device).reshape(-1)
                
                # Forward pass through global model with correct block
                # Use the network's forward method with chosen_block parameter
                tail_output, aux_output_s, aux_output_t, y_new = self.global_model(
                    x=images,
                    y=labels,
                    chosen_block=chosen_block,
                    client_idx=client_idx
                )
                outputs = tail_output
                
                # If outputs has more dimensions than expected, take mean across patches
                if outputs.dim() == 3:  # [batch, patches, classes]
                    outputs = outputs.mean(dim=1)  # Average across patches
                
                probabilities = torch.softmax(outputs, dim=1)
                _, predicted = torch.max(outputs, 1)
                
                all_predictions.extend(predicted.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
                all_probabilities.extend(probabilities.cpu().numpy())
        
        # Convert to numpy arrays
        all_predictions = np.array(all_predictions)
        all_labels = np.array(all_labels)
        all_probabilities = np.array(all_probabilities)
        
        # Calculate metrics
        accuracy = (all_predictions == all_labels).mean()
        
        from sklearn.metrics import balanced_accuracy_score, f1_score
        balanced_acc = balanced_accuracy_score(all_labels, all_predictions)
        f1 = f1_score(all_labels, all_predictions, average='macro')
        
        metrics = {
            'accuracy': accuracy,
            'balanced_accuracy': balanced_acc,
            'f1_score': f1,
            'predictions': all_predictions,
            'labels': all_labels,
            'probabilities': all_probabilities
        }
        
        return metrics
    
    def save_personalized_models(self):
        """Save all personalized models"""
        print("\nSaving personalized models...")
        
        for client_idx, model in self.personalized_models.items():
            model_path = os.path.join(self.save_dir, f'personalized_model_client_{client_idx}.pth')
            torch.save({
                'client_idx': client_idx,
                'model_state_dict': model.state_dict(),
                'args': self.args
            }, model_path)
            print(f"✅ Personalized model for client {client_idx} saved to: {model_path}")
    
    def run_full_personalization(self):
        """Run the complete personalization pipeline"""
        print(f"\n{'='*80}")
        print("STARTING POST-PROCESSING PERSONALIZATION")
        print(f"{'='*80}")
        
        # Fine-tune on each client
        for client_idx in range(self.args.num_clients):
            self.fine_tune_client(client_idx)
        
        # Compare global vs personalized
        comparison_results = self.compare_global_vs_personalized()
        
        # Save results
        self.save_personalized_models()
        
        # Save comparison results
        comparison_path = os.path.join(self.save_dir, 'global_vs_personalized_comparison.json')
        with open(comparison_path, 'w') as f:
            # Convert numpy arrays to lists for JSON serialization
            json_results = {}
            for client_idx, results in comparison_results.items():
                json_results[client_idx] = results
            json.dump(json_results, f, indent=2)
        
        print(f"✅ Comparison results saved to: {comparison_path}")
        
        # Generate summary
        self.generate_personalization_summary(comparison_results)
        
        return comparison_results
    
    def generate_personalization_summary(self, comparison_results):
        """Generate a summary of personalization results"""
        print(f"\n{'='*60}")
        print("PERSONALIZATION SUMMARY")
        print(f"{'='*60}")
        
        avg_accuracy_improvement = np.mean([r['accuracy_improvement'] for r in comparison_results.values()])
        avg_balanced_accuracy_improvement = np.mean([r['balanced_accuracy_improvement'] for r in comparison_results.values()])
        avg_f1_improvement = np.mean([r['f1_improvement'] for r in comparison_results.values()])
        
        print(f"Average Accuracy Improvement: {avg_accuracy_improvement:+.4f}")
        print(f"Average Balanced Accuracy Improvement: {avg_balanced_accuracy_improvement:+.4f}")
        print(f"Average F1 Score Improvement: {avg_f1_improvement:+.4f}")
        
        # Find best and worst improvements
        best_improvement_client = max(comparison_results.keys(), 
                                    key=lambda x: comparison_results[x]['balanced_accuracy_improvement'])
        worst_improvement_client = min(comparison_results.keys(), 
                                     key=lambda x: comparison_results[x]['balanced_accuracy_improvement'])
        
        print(f"\nBest Improvement - Client {best_improvement_client}: "
              f"{comparison_results[best_improvement_client]['balanced_accuracy_improvement']:+.4f} BAcc")
        print(f"Worst Improvement - Client {worst_improvement_client}: "
              f"{comparison_results[worst_improvement_client]['balanced_accuracy_improvement']:+.4f} BAcc")
        
        # Save summary
        summary_path = os.path.join(self.save_dir, 'personalization_summary.txt')
        with open(summary_path, 'w') as f:
            f.write("POST-PROCESSING PERSONALIZATION SUMMARY\n")
            f.write("="*50 + "\n\n")
            f.write(f"Average Accuracy Improvement: {avg_accuracy_improvement:+.4f}\n")
            f.write(f"Average Balanced Accuracy Improvement: {avg_balanced_accuracy_improvement:+.4f}\n")
            f.write(f"Average F1 Score Improvement: {avg_f1_improvement:+.4f}\n\n")
            
            f.write("Per-Client Results:\n")
            f.write("-" * 30 + "\n")
            for client_idx, results in comparison_results.items():
                f.write(f"Client {client_idx}:\n")
                f.write(f"  Accuracy: {results['global_accuracy']:.4f} → {results['personalized_accuracy']:.4f} ({results['accuracy_improvement']:+.4f})\n")
                f.write(f"  Balanced Acc: {results['global_balanced_accuracy']:.4f} → {results['personalized_balanced_accuracy']:.4f} ({results['balanced_accuracy_improvement']:+.4f})\n")
                f.write(f"  F1 Score: {results['global_f1']:.4f} → {results['personalized_f1']:.4f} ({results['f1_improvement']:+.4f})\n\n")
        
        print(f"✅ Summary saved to: {summary_path}")


def main():
    parser = argparse.ArgumentParser(description='Post-processing Personalization for FedCIAL')
    
    # Model and data arguments
    parser.add_argument('--global_model_path', type=str, required=True,
                       help='Path to the best global model checkpoint')
    parser.add_argument('--save_dir', type=str, required=True,
                       help='Directory to save personalized models and results')
    
    # Dataset arguments
    parser.add_argument('--dataset_name', type=str, default='other',
                       choices=['HAM', 'bloodmnist', 'isic2019', 'other'])
    parser.add_argument('--num_clients', type=int, default=3,
                       help='Number of clients')
    parser.add_argument('--num_classes', type=int, default=2,
                       help='Number of classes')
    parser.add_argument('--input_size', type=int, default=224,
                       help='Input image size')
    parser.add_argument('--batch_size', type=int, default=8,
                       help='Batch size for personalization')
    parser.add_argument('--root_dir', type=str, required=True,
                       help='Root directory for dataset images')
    parser.add_argument('--csv_file_path', type=str, required=True,
                       help='CSV file path for dataset')
    parser.add_argument('--num_workers', type=int, default=8,
                       help='Number of data loading workers')
    parser.add_argument('--noaugmentation', type=bool, default=False,
                       help='Disable data augmentation')
    
    # Model arguments
    parser.add_argument('--model_name', type=str, default='vit_base_r50_s16_224',
                       help='Model name')
    parser.add_argument('--pretrained', type=bool, default=True,
                       help='Use pretrained model')
    parser.add_argument('--DP', type=bool, default=False,
                       help='Differential privacy')
    
    # Personalization arguments
    parser.add_argument('--personalization_epochs', type=int, default=50,
                       help='Number of epochs for personalization fine-tuning')
    parser.add_argument('--personalization_lr', type=float, default=1e-5,
                       help='Learning rate for personalization')
    parser.add_argument('--freeze_backbone', type=bool, default=True,
                       help='Freeze backbone layers during personalization')
    
    # Device arguments
    parser.add_argument('--dev_id', type=int, default=0,
                       help='CUDA device ID')
    
    args = parser.parse_args()
    
    # Create trainer
    trainer = PersonalizedModelTrainer(args, args.global_model_path, args.save_dir)
    
    # Run personalization
    results = trainer.run_full_personalization()
    
    print(f"\n🎉 Post-processing personalization completed!")
    print(f"Results saved in: {args.save_dir}")


if __name__ == "__main__":
    main()
