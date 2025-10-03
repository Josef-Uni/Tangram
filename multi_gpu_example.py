#!/usr/bin/env python3
"""
Example usage of Tangram with multi-GPU support.
This script shows how to use the new device_ids parameter for multi-GPU training.
"""

import torch
import numpy as np
import scanpy as sc
import tangram as tg

def main():
    """Example usage of multi-GPU Tangram."""

    print("🚀 Tangram Multi-GPU Example")
    print("=" * 40)

    # Check GPU availability
    if not torch.cuda.is_available():
        print("❌ CUDA not available. This example requires CUDA.")
        return

    gpu_count = torch.cuda.device_count()
    print(f"📊 Available GPUs: {gpu_count}")

    # Configure devices based on availability
    if gpu_count >= 4:
        device_ids = [0, 1, 2, 3]  # Use 4 GPUs
        print(f"🔥 Using 4 GPUs: {device_ids}")
    elif gpu_count >= 2:
        device_ids = [0, 1]  # Use 2 GPUs
        print(f"⚡ Using 2 GPUs: {device_ids}")
    else:
        device_ids = None  # Single GPU
        print("📱 Using single GPU")

    # Load your data here
    # adata_sc = sc.read_h5ad("your_single_cell_data.h5ad")
    # adata_sp = sc.read_h5ad("your_spatial_data.h5ad")

    # For this example, we'll create synthetic data
    print("\n📦 Creating example data...")
    n_cells = 5000   # Larger dataset to benefit from multi-GPU
    n_spots = 2000
    n_genes = 3000

    np.random.seed(42)
    adata_sc = sc.AnnData(
        X=np.random.negative_binomial(5, 0.3, size=(n_cells, n_genes)).astype(np.float32)
    )
    adata_sc.var_names = [f"Gene_{i}" for i in range(n_genes)]
    adata_sc.obs_names = [f"Cell_{i}" for i in range(n_cells)]

    adata_sp = sc.AnnData(
        X=np.random.negative_binomial(3, 0.4, size=(n_spots, n_genes)).astype(np.float32)
    )
    adata_sp.var_names = [f"Gene_{i}" for i in range(n_genes)]
    adata_sp.obs_names = [f"Spot_{i}" for i in range(n_spots)]

    # Add spatial coordinates (required for spatial extensions)
    adata_sp.obsm['spatial'] = np.random.rand(n_spots, 2) * 100

    print(f"   Single cell data: {adata_sc.shape}")
    print(f"   Spatial data: {adata_sp.shape}")

    # Preprocess data
    print("\n🔧 Preprocessing data...")
    tg.pp_adatas(adata_sc, adata_sp, genes=adata_sc.var_names[:1000])  # Use top genes

    # Map cells to space using multi-GPU
    print(f"\n🎯 Mapping cells to space with multi-GPU...")

    if device_ids is not None:
        print(f"   Using DataParallel across GPUs: {device_ids}")
    else:
        print("   Using single GPU")

    ad_map = tg.map_cells_to_space(
        adata_sc,
        adata_sp,
        mode='cells',              # or 'clusters' for faster training
        device='cuda:0',           # Primary device
        device_ids=device_ids,     # Multi-GPU devices
        num_epochs=1000,           # Full training
        learning_rate=0.1,
        lambda_d=1.0,              # Density regularization
        lambda_r=0.01,             # Entropy regularization
        verbose=True,
        density_prior='rna_count_based'
    )

    print("✅ Mapping completed!")
    print(f"   Mapping matrix shape: {ad_map.shape}")

    # Project genes to space
    print("\n🧬 Projecting genes to space...")
    ad_ge = tg.project_genes(ad_map, adata_sc)

    print("✅ Gene projection completed!")
    print(f"   Projected gene expression shape: {ad_ge.shape}")

    # Optional: Save results
    # ad_map.write("tangram_mapping_multi_gpu.h5ad")
    # ad_ge.write("tangram_gene_expression_multi_gpu.h5ad")

    print("\n🎉 Multi-GPU Tangram mapping completed successfully!")

    # Performance tips
    print("\n💡 Performance Tips:")
    print("   • Use mode='clusters' for even faster training on large datasets")
    print("   • Increase batch size by using more GPUs (device_ids=[0,1,2,3])")
    print("   • Monitor GPU memory usage with nvidia-smi")
    print("   • For very large datasets, consider data splitting approach")

if __name__ == "__main__":
    main()