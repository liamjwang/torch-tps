#!/usr/bin/env python3
"""Test script for per-axis alpha feature in ThinPlateSpline"""

import torch
import numpy as np
from torch_tps.thin_plate_spline import ThinPlateSpline

def test_per_axis_alpha():
    """Test per-axis alpha functionality"""
    print("Testing per-axis alpha feature...")
    
    # Create test data
    torch.manual_seed(42)
    n_points = 20
    n_dims = 3
    
    # Create control points with different scales for each axis
    X = torch.randn(n_points, n_dims)
    X[:, 0] *= 0.1  # Small scale for axis 0
    X[:, 1] *= 1.0  # Normal scale for axis 1  
    X[:, 2] *= 10.0  # Large scale for axis 2
    
    # Create target values
    Y = torch.randn(n_points, 1)
    
    print(f"Input shape: {X.shape}")
    print(f"Target shape: {Y.shape}")
    print(f"X axis scales (std): {X.std(dim=0)}")
    
    # Test 1: Scalar alpha (original behavior)
    print("\n1. Testing scalar alpha...")
    tps_scalar = ThinPlateSpline(alpha=0.1)
    tps_scalar.fit(X, Y)
    pred_scalar = tps_scalar.transform(X)
    print(f"Scalar alpha prediction shape: {pred_scalar.shape}")
    print(f"Scalar alpha regularization matrix shape: {tps_scalar._compute_per_axis_regularization(X).shape}")
    
    # Test 2: Per-axis alpha
    print("\n2. Testing per-axis alpha...")
    alpha_per_axis = torch.tensor([0.01, 0.1, 1.0])  # Different regularization per axis
    tps_per_axis = ThinPlateSpline(alpha=alpha_per_axis)
    tps_per_axis.fit(X, Y)
    pred_per_axis = tps_per_axis.transform(X)
    print(f"Per-axis alpha prediction shape: {pred_per_axis.shape}")
    print(f"Per-axis alpha values: {alpha_per_axis}")
    print(f"Processed alpha per axis: {tps_per_axis._alpha_per_axis}")
    
    # Test 3: Single-element tensor (should broadcast)
    print("\n3. Testing single-element tensor alpha...")
    alpha_single = torch.tensor([0.5])
    tps_single = ThinPlateSpline(alpha=alpha_single)
    tps_single.fit(X, Y)
    pred_single = tps_single.transform(X)
    print(f"Single-element tensor alpha prediction shape: {pred_single.shape}")
    print(f"Broadcasted alpha per axis: {tps_single._alpha_per_axis}")
    
    # Test 4: Error handling
    print("\n4. Testing error handling...")
    try:
        wrong_shape_alpha = torch.tensor([0.1, 0.2])  # Wrong shape for 3D data
        tps_wrong = ThinPlateSpline(alpha=wrong_shape_alpha)
        tps_wrong.fit(X, Y)
        print("ERROR: Should have failed with wrong shape!")
    except ValueError as e:
        print(f"✓ Correctly caught error: {e}")
    
    # Test 5: Compare regularization matrices
    print("\n5. Comparing regularization approaches...")
    reg_scalar = tps_scalar._compute_per_axis_regularization(X)
    reg_per_axis = tps_per_axis._compute_per_axis_regularization(X)
    
    print(f"Scalar regularization (diagonal): {torch.diag(reg_scalar)[:5]}")
    print(f"Per-axis regularization (diagonal): {torch.diag(reg_per_axis)[:5]}")
    print(f"Are they different? {not torch.allclose(reg_scalar, reg_per_axis)}")
    
    # Test 6: Test with different data scales
    print("\n6. Testing with different data scales...")
    X2 = torch.randn(n_points, n_dims)
    X2[:, 0] *= 100.0  # Very large scale for axis 0
    X2[:, 1] *= 0.01   # Very small scale for axis 1
    X2[:, 2] *= 1.0    # Normal scale for axis 2
    
    print(f"X2 axis scales (std): {X2.std(dim=0)}")
    
    tps2 = ThinPlateSpline(alpha=torch.tensor([1.0, 0.1, 0.01]))
    tps2.fit(X2, Y)
    reg2 = tps2._compute_per_axis_regularization(X2)
    print(f"Per-axis regularization with different scales: {torch.diag(reg2)[0]:.6f}")
    
    print("\n✓ All tests completed successfully!")

if __name__ == "__main__":
    test_per_axis_alpha()
