#!/usr/bin/env python3
"""
Test script for the dataset-aware FedCial implementation
Tests both DDI (3 labels) and Fitzpatrick17k (6 labels) configurations
"""

import torch
import numpy as np
import sys
import os

# Add current directory to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from models import FeSVBiS, SplitFeSViBS
from fairness_metrics import FairnessMetrics
from dataset_fst_config import DatasetFSTConfig
import torch.nn as nn

def test_dataset_fst_config():
    """Test the dataset FST configuration system"""
    print("Testing dataset FST configuration...")
    
    # Test DDI configuration (3 clients, 'other' dataset)
    ddi_config = DatasetFSTConfig.get_dataset_config('other', 3)
    print(f"✓ DDI Config: {ddi_config['fst_system']}, {ddi_config['num_fst_labels']} labels")
    assert ddi_config['fst_system'] == 'ddi'
    assert ddi_config['num_fst_labels'] == 3
    assert ddi_config['domain_classifier_output_size'] == 3
    
    # Test Fitzpatrick17k configuration (6 clients, 'other' dataset)
    f17k_config = DatasetFSTConfig.get_dataset_config('other', 6)
    print(f"✓ Fitzpatrick17k Config: {f17k_config['fst_system']}, {f17k_config['num_fst_labels']} labels")
    assert f17k_config['fst_system'] == 'fitzpatrick17k'
    assert f17k_config['num_fst_labels'] == 6
    assert f17k_config['domain_classifier_output_size'] == 6
    
    # Test client assignments
    for client in range(3):
        ddi_fst = DatasetFSTConfig.get_random_fst_for_client(client, ddi_config)
        ddi_domain = DatasetFSTConfig.get_domain_label(ddi_fst, ddi_config)
        print(f"✓ DDI Client {client}: FST {ddi_fst} -> Domain {ddi_domain}")
    
    for client in range(6):
        f17k_fst = DatasetFSTConfig.get_random_fst_for_client(client, f17k_config)
        f17k_domain = DatasetFSTConfig.get_domain_label(f17k_fst, f17k_config)
        print(f"✓ F17k Client {client}: FST {f17k_fst} -> Domain {f17k_domain}")
    
    print("✓ Dataset FST configuration test passed!\n")

def test_ddi_network():
    """Test FeSVBiS network with DDI configuration (3 clients)"""
    print("Testing DDI network configuration...")
    
    try:
        device = 'cpu'
        network = FeSVBiS(
            ViT_name='vit_base_r50_s16_224',
            num_classes=7,
            alpha=0.5,
            device=device,
            segmentation=False,
            prop_type='fedcial',
            num_clients=3,
            in_channels=3,
            ViT_pretrained=False,
            dataset_name='other'  # DDI dataset
        ).to(device)
        
        # Test domain classifier output size (should be 3 for DDI)
        test_input = torch.randn(32, 768).to(device)
        domain_output = network.domain_classifier[0](test_input)
        
        print(f"✓ DDI Domain classifier output shape: {domain_output.shape}")
        assert domain_output.shape == (32, 3), f"Expected (32, 3) for DDI, got {domain_output.shape}"
        
        # Test FST configuration
        assert network.fst_config['fst_system'] == 'ddi'
        assert network.fst_config['num_fst_labels'] == 3
        
        print("✓ DDI network test passed!\n")
        
    except Exception as e:
        print(f"✗ DDI network test failed: {e}")
        return False
    
    return True

def test_fitzpatrick17k_network():
    """Test FeSVBiS network with Fitzpatrick17k configuration (6 clients)"""
    print("Testing Fitzpatrick17k network configuration...")
    
    try:
        device = 'cpu'
        network = FeSVBiS(
            ViT_name='vit_base_r50_s16_224',
            num_classes=7,
            alpha=0.5,
            device=device,
            segmentation=False,
            prop_type='fedcial',
            num_clients=6,
            in_channels=3,
            ViT_pretrained=False,
            dataset_name='other'  # Fitzpatrick17k dataset (uses 'other' with 6 clients)
        ).to(device)
        
        # Test domain classifier output size (should be 6 for Fitzpatrick17k)
        test_input = torch.randn(32, 768).to(device)
        domain_output = network.domain_classifier[0](test_input)
        
        print(f"✓ Fitzpatrick17k Domain classifier output shape: {domain_output.shape}")
        assert domain_output.shape == (32, 6), f"Expected (32, 6) for Fitzpatrick17k, got {domain_output.shape}"
        
        # Test FST configuration
        assert network.fst_config['fst_system'] == 'fitzpatrick17k'
        assert network.fst_config['num_fst_labels'] == 6
        
        print("✓ Fitzpatrick17k network test passed!\n")
        
    except Exception as e:
        print(f"✗ Fitzpatrick17k network test failed: {e}")
        return False
    
    return True

def test_fairness_metrics_with_configs():
    """Test fairness metrics with different dataset configurations"""
    print("Testing fairness metrics with dataset configurations...")
    
    # Test DDI fairness metrics
    ddi_config = DatasetFSTConfig.get_dataset_config('other', 3)
    ddi_fairness = FairnessMetrics(num_fst=3, fst_config=ddi_config)
    
    # Create sample data for DDI (3 labels)
    batch_size = 100
    predictions = torch.randn(batch_size, 7)  # 7 classes
    labels = torch.randint(0, 7, (batch_size,))
    fst_labels = torch.randint(0, 3, (batch_size,))  # 3 FST labels for DDI
    
    ddi_metrics = ddi_fairness.calculate_fst_metrics(
        predictions, labels, fst_labels, epoch=0, client_idx=0
    )
    
    print(f"✓ DDI Fairness metrics: {len(ddi_metrics)} metrics calculated")
    
    # Test Fitzpatrick17k fairness metrics
    f17k_config = DatasetFSTConfig.get_dataset_config('other', 6)
    f17k_fairness = FairnessMetrics(num_fst=6, fst_config=f17k_config)
    
    fst_labels_6 = torch.randint(0, 6, (batch_size,))  # 6 FST labels for Fitzpatrick17k
    
    f17k_metrics = f17k_fairness.calculate_fst_metrics(
        predictions, labels, fst_labels_6, epoch=0, client_idx=0
    )
    
    print(f"✓ Fitzpatrick17k Fairness metrics: {len(f17k_metrics)} metrics calculated")
    
    print("✓ Fairness metrics with configurations test passed!\n")

def test_fst_assignment_logic():
    """Test the FST assignment logic for both datasets"""
    print("Testing FST assignment logic...")
    
    # Test DDI assignment logic
    ddi_config = DatasetFSTConfig.get_dataset_config('other', 3)
    
    for client in range(3):
        fst = DatasetFSTConfig.get_random_fst_for_client(client, ddi_config)
        domain_label = DatasetFSTConfig.get_domain_label(fst, ddi_config)
        
        # Verify DDI mapping
        if client == 0:
            assert fst in [0, 1], f"Client 0 should get FST 0 or 1, got {fst}"
        elif client == 1:
            assert fst in [2, 3], f"Client 1 should get FST 2 or 3, got {fst}"
        else:
            assert fst in [4, 5], f"Client 2 should get FST 4 or 5, got {fst}"
        
        print(f"✓ DDI Client {client}: FST {fst} -> Domain {domain_label}")
    
    # Test Fitzpatrick17k assignment logic
    f17k_config = DatasetFSTConfig.get_dataset_config('other', 6)
    
    for client in range(6):
        fst = DatasetFSTConfig.get_random_fst_for_client(client, f17k_config)
        domain_label = DatasetFSTConfig.get_domain_label(fst, f17k_config)
        
        # Verify Fitzpatrick17k mapping (1:1)
        assert fst == client, f"Client {client} should get FST {client}, got {fst}"
        assert domain_label == client, f"Domain label should equal FST for Fitzpatrick17k"
        
        print(f"✓ Fitzpatrick17k Client {client}: FST {fst} -> Domain {domain_label}")
    
    print("✓ FST assignment logic test passed!\n")

def main():
    """Run all tests"""
    print("=== TESTING DATASET-AWARE FEDCIAL IMPLEMENTATION ===\n")
    
    tests = [
        test_dataset_fst_config,
        test_ddi_network,
        test_fitzpatrick17k_network,
        test_fairness_metrics_with_configs,
        test_fst_assignment_logic
    ]
    
    passed = 0
    total = len(tests)
    
    for test in tests:
        try:
            result = test()
            if result is not False:
                passed += 1
        except Exception as e:
            print(f"✗ Test {test.__name__} failed: {e}\n")
    
    print(f"=== TEST RESULTS ===")
    print(f"Passed: {passed}/{total}")
    print(f"Success rate: {passed/total*100:.1f}%")
    
    if passed == total:
        print("🎉 All tests passed! Dataset-aware implementation is ready.")
        print("\n=== SUMMARY ===")
        print("✓ DDI Dataset (3 clients): 3 FST labels, domain classifier output size 3")
        print("✓ Fitzpatrick17k Dataset (6 clients): 6 FST labels, domain classifier output size 6")
        print("✓ Automatic dataset detection and configuration")
        print("✓ Fairness metrics adapted for both dataset types")
        print("✓ FST assignment logic handles both systems correctly")
    else:
        print("⚠️  Some tests failed. Please check the implementation.")
    
    return passed == total

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
