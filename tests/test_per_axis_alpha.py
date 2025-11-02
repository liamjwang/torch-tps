#!/usr/bin/env python3
"""
Unit tests for per-axis alpha functionality in Thin Plate Spline implementation.
"""

import unittest

import torch

from torch_tps.thin_plate_spline import ThinPlateSpline


class TestPerAxisAlpha(unittest.TestCase):
    """Test cases for per-axis alpha functionality"""

    def setUp(self):
        """Set up test data"""
        torch.manual_seed(42)
        self.n_points = 30
        self.d = 3  # 3D data to test per-axis behavior
        self.v = 1
        
        # Create test data with different scales along each axis
        # This makes it easier to detect per-axis differences
        self.X = torch.randn(self.n_points, self.d)
        # Scale each axis differently to emphasize axis-specific behavior
        self.X[:, 0] *= 10.0  # Large scale on axis 0
        self.X[:, 1] *= 1.0   # Normal scale on axis 1
        self.X[:, 2] *= 0.1   # Small scale on axis 2
        
        # Create output values
        self.Y = torch.sin(self.X[:, 0:1]) + 0.1 * torch.cos(self.X[:, 1:2]) + 0.01 * torch.randn(self.n_points, self.v)

    def test_process_alpha_scalar(self):
        """Test processing scalar alpha parameter"""
        tps = ThinPlateSpline(alpha=0.5, device="cpu")
        
        # Process alpha for 3D data
        alpha_per_axis = tps._process_alpha_parameter(0.5, d=3)
        
        # Should be a tensor of shape (3,) with all values equal to 0.5
        self.assertEqual(alpha_per_axis.shape, (3,))
        self.assertTrue(torch.allclose(alpha_per_axis, torch.tensor([0.5, 0.5, 0.5])))

    def test_process_alpha_per_axis_tensor(self):
        """Test processing per-axis alpha tensor"""
        tps = ThinPlateSpline(device="cpu")
        
        # Test with per-axis values
        alpha_tensor = torch.tensor([0.1, 0.5, 1.0])
        alpha_per_axis = tps._process_alpha_parameter(alpha_tensor, d=3)
        
        # Should preserve the per-axis values
        self.assertEqual(alpha_per_axis.shape, (3,))
        self.assertTrue(torch.allclose(alpha_per_axis, torch.tensor([0.1, 0.5, 1.0])))

    def test_process_alpha_singleton_tensor(self):
        """Test processing singleton tensor alpha"""
        tps = ThinPlateSpline(device="cpu")
        
        # Test with shape (1,) tensor
        alpha_tensor = torch.tensor([0.7])
        alpha_per_axis = tps._process_alpha_parameter(alpha_tensor, d=3)
        
        # Should broadcast to all dimensions
        self.assertEqual(alpha_per_axis.shape, (3,))
        self.assertTrue(torch.allclose(alpha_per_axis, torch.tensor([0.7, 0.7, 0.7])))

    def test_compute_per_axis_regularization_uniform_alpha(self):
        """Test per-axis regularization with uniform alpha"""
        tps = ThinPlateSpline(alpha=0.5, device="cpu")
        tps._alpha_per_axis = tps._process_alpha_parameter(0.5, d=self.d)
        
        # Compute regularization matrix
        alpha_reg = tps._compute_per_axis_regularization(self.X)
        
        # Should be diagonal with value 0.5
        expected = 0.5 * torch.eye(self.n_points, dtype=self.X.dtype, device="cpu")
        self.assertTrue(torch.allclose(alpha_reg, expected, rtol=1e-6))

    def test_compute_per_axis_regularization_different_alpha_values(self):
        """Test per-axis regularization with different alpha values per axis"""
        tps = ThinPlateSpline(device="cpu")
        
        # Use different alpha values per axis
        alpha_per_axis = torch.tensor([0.1, 0.5, 1.0])
        tps._alpha_per_axis = alpha_per_axis
        
        # Compute regularization matrix
        alpha_reg = tps._compute_per_axis_regularization(self.X)
        
        # With the fix, per-axis regularization uses geometric mean for diagonal
        # The main per-axis effect comes from coordinate scaling in _radial_distance
        
        # Check it's diagonal (correct shape)
        self.assertEqual(alpha_reg.shape, (self.n_points, self.n_points))
        diagonal = torch.diag(alpha_reg)
        
        # All diagonal values should be the same (using geometric mean)
        diagonal_values = diagonal.unique()
        
        print(f"\nPer-axis alpha values: {alpha_per_axis.tolist()}")
        print(f"Computed regularization diagonal values: {diagonal_values.tolist()}")
        print(f"Geometric mean alpha: {torch.prod(alpha_per_axis) ** (1.0 / len(alpha_per_axis)):.6f}")
        
        # Should use geometric mean
        expected_alpha = torch.prod(alpha_per_axis) ** (1.0 / len(alpha_per_axis))
        self.assertEqual(len(diagonal_values), 1, "Should have single diagonal value")
        self.assertAlmostEqual(diagonal[0].item(), expected_alpha.item(), places=5,
                             msg="Should use geometric mean of per-axis alpha values")

    def test_fit_with_uniform_vs_per_axis_alpha(self):
        """Test that uniform and per-axis alpha produce different results"""
        # Fit with uniform alpha
        tps_uniform = ThinPlateSpline(alpha=0.5, device="cpu")
        tps_uniform.fit(self.X, self.Y)
        params_uniform = tps_uniform.parameters.clone()
        
        # Fit with per-axis alpha (different values)
        alpha_per_axis = torch.tensor([0.1, 0.5, 1.0])
        tps_per_axis = ThinPlateSpline(alpha=alpha_per_axis, device="cpu")
        tps_per_axis.fit(self.X, self.Y)
        params_per_axis = tps_per_axis.parameters.clone()
        
        # Compute geometric mean (new implementation)
        geometric_mean = torch.prod(alpha_per_axis) ** (1.0 / len(alpha_per_axis))
        
        # Fit with geometric mean scalar alpha
        tps_geometric = ThinPlateSpline(alpha=geometric_mean.item(), device="cpu")
        tps_geometric.fit(self.X, self.Y)
        params_geometric = tps_geometric.parameters.clone()
        
        # Per-axis alpha should produce DIFFERENT results than uniform
        # because coordinate scaling changes the distance metric
        diff_per_axis_vs_uniform = torch.norm(params_per_axis - params_uniform).item()
        diff_per_axis_vs_geometric = torch.norm(params_per_axis - params_geometric).item()
        
        print(f"\nUniform alpha: 0.5")
        print(f"Per-axis alpha: {alpha_per_axis.tolist()}")
        print(f"Geometric mean alpha: {geometric_mean.item():.6f}")
        print(f"Difference (per-axis vs uniform): {diff_per_axis_vs_uniform:.10f}")
        print(f"Difference (per-axis vs geometric mean): {diff_per_axis_vs_geometric:.10f}")
        
        # With the fix, per-axis alpha should produce different results than uniform
        # because coordinate scaling changes how distances are computed
        self.assertGreater(diff_per_axis_vs_uniform, 1e-6,
                          "Per-axis alpha should produce different results than uniform alpha")
        
        # Per-axis alpha should also be different from geometric mean scalar
        # because the coordinate scaling in _radial_distance changes the distance metric
        self.assertGreater(diff_per_axis_vs_geometric, 1e-6,
                          "Per-axis alpha should produce different results than geometric mean scalar")

    def test_regularization_matrix_structure(self):
        """Test that regularization matrix has correct structure"""
        tps = ThinPlateSpline(alpha=0.5, device="cpu")
        tps._alpha_per_axis = tps._process_alpha_parameter(0.5, d=self.d)
        
        alpha_reg = tps._compute_per_axis_regularization(self.X)
        
        # Should be square
        self.assertEqual(alpha_reg.shape[0], alpha_reg.shape[1])
        self.assertEqual(alpha_reg.shape[0], self.n_points)
        
        # Should be symmetric
        self.assertTrue(torch.allclose(alpha_reg, alpha_reg.T))
        
        # Should be diagonal (for current implementation)
        off_diagonal = alpha_reg.clone()
        off_diagonal.fill_diagonal_(0.0)
        self.assertTrue(torch.allclose(off_diagonal, torch.zeros_like(off_diagonal)))

    def test_per_axis_alpha_with_different_data_scales(self):
        """Test per-axis alpha with data that has different scales per axis"""
        # Create data with very different scales
        X_imbalanced = torch.randn(self.n_points, self.d)
        X_imbalanced[:, 0] *= 100.0  # Very large
        X_imbalanced[:, 1] *= 1.0    # Normal
        X_imbalanced[:, 2] *= 0.01   # Very small
        
        # Use very different alpha values per axis
        alpha_per_axis = torch.tensor([10.0, 1.0, 0.1])
        
        tps = ThinPlateSpline(alpha=alpha_per_axis, device="cpu")
        tps._alpha_per_axis = tps._process_alpha_parameter(alpha_per_axis, d=self.d)
        
        # Compute regularization
        alpha_reg = tps._compute_per_axis_regularization(X_imbalanced)
        
        # Check geometric mean
        geometric_mean = torch.prod(alpha_per_axis) ** (1.0 / len(alpha_per_axis))
        
        print(f"\nPer-axis alpha: {alpha_per_axis.tolist()}")
        print(f"Geometric mean alpha: {geometric_mean.item():.6f}")
        print(f"Regularization diagonal value: {torch.diag(alpha_reg)[0].item():.6f}")
        
        # The geometric mean should match the regularization value
        self.assertAlmostEqual(geometric_mean.item(), torch.diag(alpha_reg)[0].item(), 
                              places=5,
                              msg="Regularization should use geometric mean of per-axis alpha values")

    def test_alpha_parameter_validation(self):
        """Test alpha parameter validation"""
        tps = ThinPlateSpline(device="cpu")
        
        # Should accept scalar
        alpha = tps._process_alpha_parameter(0.5, d=3)
        self.assertEqual(alpha.shape, (3,))
        
        # Should accept shape (d,) tensor
        alpha = tps._process_alpha_parameter(torch.tensor([0.1, 0.5, 1.0]), d=3)
        self.assertEqual(alpha.shape, (3,))
        
        # Should accept shape (1,) tensor
        alpha = tps._process_alpha_parameter(torch.tensor([0.5]), d=3)
        self.assertEqual(alpha.shape, (3,))
        
        # Should reject wrong shape
        with self.assertRaises(ValueError):
            tps._process_alpha_parameter(torch.tensor([0.1, 0.5]), d=3)
        
        # Should reject invalid type
        with self.assertRaises(ValueError):
            tps._process_alpha_parameter([0.1, 0.5, 1.0], d=3)


if __name__ == "__main__":
    unittest.main()

