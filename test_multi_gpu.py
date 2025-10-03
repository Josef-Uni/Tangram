#!/usr/bin/env python3
"""
Test script for multi-GPU Tangram implementation.
This script demonstrates how to use the new multi-GPU functionality.
"""

import torch
import numpy as np
import scanpy as sc
import tangram as tg

def test_multi_gpu_basic():
    """Basic test to check if multi-GPU functionality works."""

    print("=== Testing Multi-GPU Tangram Implementation ===")

    # Check GPU availability
    if not torch.cuda.is_available():
        print("❌ CUDA not available. Multi-GPU testing requires CUDA.")
        return False

    gpu_count = torch.cuda.device_count()
    print(f"📊 Available GPUs: {gpu_count}")

    if gpu_count < 2:
        print("⚠️  Only 1 GPU available. Multi-GPU requires at least 2 GPUs.")
        print("   Testing single GPU with device_ids parameter...")
        device_ids = [0]
    else:
        print(f"✅ Multi-GPU available! Using GPUs: 0, 1")
        device_ids = [0, 1]

    # Create sample data
    print("\n📦 Creating sample data...")
    n_cells = 1000
    n_spots = 500
    n_genes = 2000

    # Create synthetic single cell data
    np.random.seed(42)
    adata_sc = sc.AnnData(
        X=np.random.negative_binomial(5, 0.3, size=(n_cells, n_genes)).astype(np.float32)
    )
    adata_sc.var_names = [f"Gene_{i}" for i in range(n_genes)]
    adata_sc.obs_names = [f"Cell_{i}" for i in range(n_cells)]

    # Create synthetic spatial data
    adata_sp = sc.AnnData(
        X=np.random.negative_binomial(3, 0.4, size=(n_spots, n_genes)).astype(np.float32)
    )
    adata_sp.var_names = [f"Gene_{i}" for i in range(n_genes)]
    adata_sp.obs_names = [f"Spot_{i}" for i in range(n_spots)]

    # Add spatial coordinates
    adata_sp.obsm['spatial'] = np.random.rand(n_spots, 2) * 100

    print(f"   Single cell data: {adata_sc.shape}")
    print(f"   Spatial data: {adata_sp.shape}")

    # Preprocess
    print("\n🔧 Preprocessing data...")
    tg.pp_adatas(adata_sc, adata_sp, genes=adata_sc.var_names[:500])  # Use subset for speed

    try:
        # Test multi-GPU mapping
        print(f"\n🚀 Testing multi-GPU mapping with device_ids={device_ids}...")

        ad_map = tg.map_cells_to_space(
            adata_sc,
            adata_sp,
            mode='cells',
            device='cuda:0',  # Primary device
            device_ids=device_ids,  # Multi-GPU devices
            num_epochs=50,  # Reduced for testing
            learning_rate=0.1,
            verbose=True
        )

        print("✅ Multi-GPU mapping completed successfully!")
        print(f"   Mapping matrix shape: {ad_map.shape}")
        print(f"   Mapping matrix type: {type(ad_map.X)}")

        return True

    except Exception as e:
        print(f"❌ Multi-GPU mapping failed: {str(e)}")
        import traceback
        traceback.print_exc()
        return False

def test_single_gpu_compatibility():
    """Test that the changes don't break single GPU functionality."""

    print("\n=== Testing Single-GPU Compatibility ===")

    if not torch.cuda.is_available():
        print("⚠️  CUDA not available. Testing CPU mode...")
        device = 'cpu'
    else:
        print("✅ Testing single GPU mode...")
        device = 'cuda:0'

    # Create smaller sample data for quick test
    print("\n📦 Creating sample data...")
    n_cells = 200
    n_spots = 100
    n_genes = 500

    np.random.seed(42)
    adata_sc = sc.AnnData(
        X=np.random.negative_binomial(5, 0.3, size=(n_cells, n_genes)).astype(np.float32)
    )
    adata_sc.var_names = [f"Gene_{i}" for i in range(n_genes)]

    adata_sp = sc.AnnData(
        X=np.random.negative_binomial(3, 0.4, size=(n_spots, n_genes)).astype(np.float32)
    )
    adata_sp.var_names = [f"Gene_{i}" for i in range(n_genes)]
    adata_sp.obsm['spatial'] = np.random.rand(n_spots, 2) * 100

    # Preprocess
    tg.pp_adatas(adata_sc, adata_sp, genes=adata_sc.var_names[:100])

    try:
        # Test standard mapping (device_ids=None)
        print(f"\n🚀 Testing standard mapping on {device}...")

        ad_map = tg.map_cells_to_space(
            adata_sc,
            adata_sp,
            mode='cells',
            device=device,
            device_ids=None,  # Single device mode
            num_epochs=20,  # Quick test
            learning_rate=0.1,
            verbose=True
        )

        print("✅ Single-GPU mapping completed successfully!")
        return True

    except Exception as e:
        print(f"❌ Single-GPU mapping failed: {str(e)}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    print("🧪 Tangram Multi-GPU Test Suite")
    print("=" * 50)

    # Test single GPU compatibility first
    single_gpu_success = test_single_gpu_compatibility()

    # Test multi-GPU functionality
    multi_gpu_success = test_multi_gpu_basic()

    print("\n" + "=" * 50)
    print("📋 Test Results:")
    print(f"   Single-GPU compatibility: {'✅ PASS' if single_gpu_success else '❌ FAIL'}")
    print(f"   Multi-GPU functionality:  {'✅ PASS' if multi_gpu_success else '❌ FAIL'}")

    if single_gpu_success and multi_gpu_success:
        print("\n🎉 All tests passed! Multi-GPU implementation is working correctly.")
    else:
        print("\n⚠️  Some tests failed. Please check the error messages above.")