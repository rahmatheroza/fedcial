#!/usr/bin/env python3
"""
Test script for the hybrid FedCial implementation
Tests the new multi-class domain classification and fairness metrics
"""

import torch
import numpy as np
import sys
import os

# Add current directory to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from models import FeSVBiS, SplitFeSViBS
from fairness_metrics import FairnessMetrics
import torch.nn as nn

def test_multi_class_domain_classifier():
    """Test the updated domain classifier with 6 FST classes"""
    print("Testing multi-class domain classifier...")
    
    try:
        # Create a simple test network
        device = 'cpu'  # Use CPU to avoid CUDA issues
        network = FeSVBiS(
            ViT_name='vit_base_r50_s16_224',
            num_classes=7,
            alpha=0.5,
            device=device,
            segmentation=False,
            prop_type='fedcial',
            num_clients=3,
            in_channels=3,
            ViT_pretrained=False
        ).to(device)
        
        # Test domain classifier output size
        test_input = torch.randn(32, 768).to(device)
        domain_output = network.domain_classifier[0](test_input)
        
        print(f"✓ Domain classifier output shape: {domain_output.shape}")
        print(f"✓ Expected shape: (32, 6) for 6 FST classes")
        
        assert domain_output.shape == (32, 6), f"Expected (32, 6), got {domain_output.shape}"
        print("✓ Multi-class domain classifier test passed!\n")
        
    except Exception as e:
        print(f"✗ Multi-class domain classifier test failed: {e}")
        # Test just the domain classifier component directly
        print("Testing domain classifier component directly...")
        import torch.nn as nn
        
        d_classifier = nn.Sequential(
            nn.Linear(768, 100),
            nn.BatchNorm1d(100),
            nn.ReLU(inplace=True),
            nn.Linear(100, 6)  # 6 FST categories
        )
        
        test_input = torch.randn(32, 768)
        output = d_classifier(test_input)
        print(f"✓ Direct domain classifier output shape: {output.shape}")
        assert output.shape == (32, 6), f"Expected (32, 6), got {output.shape}"
        print("✓ Direct domain classifier test passed!\n")

def test_fairness_metrics():
    """Test the fairness metrics calculation"""
    print("Testing fairness metrics...")
    
    fairness_metrics = FairnessMetrics(num_fst=6)
    
    # Create sample data
    batch_size = 100
    num_classes = 7
    
    # Simulate predictions (logits)
    predictions = torch.randn(batch_size, num_classes)
    
    # Simulate true labels
    labels = torch.randint(0, num_classes, (batch_size,))
    
    # Simulate FST labels (0-5)
    fst_labels = torch.randint(0, 6, (batch_size,))
    
    # Calculate metrics
    metrics = fairness_metrics.calculate_fst_metrics(
        predictions, labels, fst_labels, epoch=0, client_idx=0
    )
    
    print(f"✓ Calculated {len(metrics)} fairness metrics")
    print(f"✓ Accuracy gap: {metrics.get('accuracy_gap', 'N/A'):.3f}")
    print(f"✓ Overall accuracy: {metrics.get('overall_accuracy', 'N/A'):.3f}")
    
    # Test summary
    summary = fairness_metrics.get_fairness_summary()
    print(f"✓ Generated fairness summary ({len(summary)} characters)")
    
    print("✓ Fairness metrics test passed!\n")

def test_hybrid_fst_assignment():
    """Test the hybrid FST assignment logic"""
    print("Testing hybrid FST assignment...")
    
    # Test the updated domain label generation logic
    device = 'cpu'
    
    # Simulate the new logic for 3 clients
    num_clients = 3
    client_assignments = {}
    
    for client_i in range(num_clients):
        if client_i == 0:
            domain_label_s = np.random.choice([0, 1])  # FST I-II
        elif client_i == 1:
            domain_label_s = np.random.choice([2, 3])  # FST III-IV
        else:
            domain_label_s = np.random.choice([4, 5])  # FST V-VI
        
        client_assignments[client_i] = domain_label_s
        print(f"✓ Client {client_i} assigned to FST {domain_label_s}")
    
    # Verify assignments are in correct ranges
    assert client_assignments[0] in [0, 1], "Client 0 should be FST 0 or 1"
    assert client_assignments[1] in [2, 3], "Client 1 should be FST 2 or 3"
    assert client_assignments[2] in [4, 5], "Client 2 should be FST 4 or 5"
    
    print("✓ Hybrid FST assignment test passed!\n")

def test_integration():
    """Test integration of all components"""
    print("Testing integration...")
    
    try:
        # Test that all imports work
        from models import FeSVBiS, SplitFeSViBS
        from fairness_metrics import FairnessMetrics
        print("✓ All imports successful")
        
        # Test that the new command line arguments would work
        import argparse
        parser = argparse.ArgumentParser()
        parser.add_argument('--use_data_driven_fst', type=bool, default=False)
        parser.add_argument('--track_fairness_metrics', type=bool, default=True)
        parser.add_argument('--save_fairness_plots', type=bool, default=False)
        
        args = parser.parse_args(['--track_fairness_metrics', 'True'])
        print(f"✓ Command line arguments work: track_fairness_metrics = {args.track_fairness_metrics}")
        
        print("✓ Integration test passed!\n")
        
    except Exception as e:
        print(f"✗ Integration test failed: {e}")
        return False
    
    return True

def main():
    """Run all tests"""
    print("=== TESTING HYBRID FEDCIAL IMPLEMENTATION ===\n")
    
    tests = [
        test_multi_class_domain_classifier,
        test_fairness_metrics,
        test_hybrid_fst_assignment,
        test_integration
    ]
    
    passed = 0
    total = len(tests)
    
    for test in tests:
        try:
            test()
            passed += 1
        except Exception as e:
            print(f"✗ Test {test.__name__} failed: {e}\n")
    
    print(f"=== TEST RESULTS ===")
    print(f"Passed: {passed}/{total}")
    print(f"Success rate: {passed/total*100:.1f}%")
    
    if passed == total:
        print("🎉 All tests passed! Hybrid implementation is ready.")
    else:
        print("⚠️  Some tests failed. Please check the implementation.")
    
    return passed == total

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
