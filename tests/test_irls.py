#!/usr/bin/env python3
"""
Unit tests for IRLS (Iterative Reweighted Least Squares) functionality
in Thin Plate Spline implementation.
"""

import unittest

import numpy as np
import torch

from torch_tps.thin_plate_spline import ThinPlateSpline


class TestIRLS(unittest.TestCase):
    """Test cases for IRLS functionality"""

    def setUp(self):
        """Set up test data"""
        torch.manual_seed(42)
        self.n_points = 50
        self.d = 2
        self.v = 1
        
        # Create clean test data
        self.X = torch.randn(self.n_points, self.d)
        self.Y_clean = torch.sin(self.X[:, 0:1]) + 0.1 * torch.randn(self.n_points, self.v)
        
        # Add outliers
        self.Y_outliers = self.Y_clean.clone()
        outlier_indices = [5, 15, 25, 35, 45]
        self.Y_outliers[outlier_indices] += 3.0
        self.outlier_indices = outlier_indices

    def test_backward_compatibility(self):
        """Test that existing API still works"""
        # Original constructor should work
        tps_original = ThinPlateSpline(alpha=0.1, order=2)
        tps_original.fit(self.X, self.Y_clean)
        Y_pred_original = tps_original.transform(self.X)
        
        # New constructor with robust_fitting=False should give identical results
        tps_new = ThinPlateSpline(alpha=0.1, order=2, robust_fitting=False)
        tps_new.fit(self.X, self.Y_clean)
        Y_pred_new = tps_new.transform(self.X)
        
        # Results should be identical
        diff = torch.abs(Y_pred_original - Y_pred_new).max().item()
        self.assertLess(diff, 1e-10, "Results should be identical when robust_fitting=False")

    def test_robust_fitting_basic(self):
        """Test basic robust fitting functionality"""
        tps_robust = ThinPlateSpline(
            alpha=0.1,
            order=2,
            robust_fitting=True,
            loss_function="huber",
            max_iterations=20
        )
        
        tps_robust.fit(self.X, self.Y_outliers)
        Y_pred = tps_robust.transform(self.X)
        
        # Should converge
        history = tps_robust.get_iteration_history()
        self.assertGreater(len(history), 0, "Should have iteration history")
        self.assertLess(history[-1]['parameter_change'], 1e-5, "Should converge")

    def test_loss_functions(self):
        """Test all available loss functions"""
        loss_functions = ["huber", "tukey", "cauchy", "ransac"]
        
        for loss_func in loss_functions:
            with self.subTest(loss_function=loss_func):
                tps = ThinPlateSpline(
                    alpha=0.1,
                    order=2,
                    robust_fitting=True,
                    loss_function=loss_func,
                    max_iterations=10
                )
                
                tps.fit(self.X, self.Y_outliers)
                Y_pred = tps.transform(self.X)
                
                # Should produce valid results
                self.assertFalse(torch.isnan(Y_pred).any(), f"{loss_func} should not produce NaN")
                self.assertFalse(torch.isinf(Y_pred).any(), f"{loss_func} should not produce Inf")

    def test_ransac_functionality(self):
        """Test RANSAC specific functionality"""
        tps_ransac = ThinPlateSpline(
            alpha=0.1,
            order=2,
            robust_fitting=True,
            loss_function="ransac",
            ransac_max_iterations=50,
            ransac_threshold=0.5,
            ransac_min_samples=8
        )
        
        tps_ransac.fit(self.X, self.Y_outliers)
        
        # Test that RANSAC produces valid results
        Y_pred = tps_ransac.transform(self.X)
        self.assertFalse(torch.isnan(Y_pred).any(), "RANSAC should not produce NaN")
        self.assertFalse(torch.isinf(Y_pred).any(), "RANSAC should not produce Inf")
        
        # Test iteration history
        history = tps_ransac.get_iteration_history()
        self.assertIsInstance(history, list, "RANSAC should have iteration history")
        
        # Test fitting summary
        summary = tps_ransac.get_fitting_summary()
        self.assertEqual(summary['loss_function'], 'ransac')
        self.assertTrue(summary['robust_fitting'])
        
        # Test outlier analysis
        analysis = tps_ransac.get_outlier_analysis(self.X, self.Y_outliers)
        self.assertEqual(analysis['loss_function'], 'ransac')
        self.assertIn('outlier_count', analysis)
        self.assertIn('outlier_ratio', analysis)

    def test_ransac_parameters(self):
        """Test RANSAC parameter validation"""
        # Test with custom parameters
        tps = ThinPlateSpline(
            alpha=0.1,
            order=2,
            robust_fitting=True,
            loss_function="ransac",
            ransac_max_iterations=100,
            ransac_min_samples=10,
            ransac_threshold=1.0,
            ransac_stop_probability=0.95
        )
        
        # Should be able to create and fit
        tps.fit(self.X, self.Y_outliers)
        self.assertTrue(tps._fitted)
        
        # Test parameter access
        self.assertEqual(tps.ransac_max_iterations, 100)
        self.assertEqual(tps.ransac_min_samples, 10)
        self.assertEqual(tps.ransac_threshold, 1.0)
        self.assertEqual(tps.ransac_stop_probability, 0.95)

    def test_outlier_detection(self):
        """Test outlier detection functionality"""
        tps_robust = ThinPlateSpline(
            alpha=0.1,
            order=2,
            robust_fitting=True,
            loss_function="huber",
            max_iterations=20
        )
        
        tps_robust.fit(self.X, self.Y_outliers)
        weights = tps_robust.get_outlier_weights(self.X, self.Y_outliers)
        
        # Weights should be between 0 and 1
        self.assertTrue(torch.all(weights >= 0), "Weights should be non-negative")
        self.assertTrue(torch.all(weights <= 1), "Weights should be <= 1")
        
        # Outliers should have lower weights
        outlier_weights = weights[self.outlier_indices].mean()
        clean_weights = weights.mean()
        self.assertLess(outlier_weights.item(), clean_weights.item(), 
                       "Outliers should have lower weights")

    def test_convergence_criteria(self):
        """Test convergence criteria"""
        tps = ThinPlateSpline(
            alpha=0.1,
            order=2,
            robust_fitting=True,
            loss_function="huber",
            max_iterations=100,
            convergence_threshold=1e-8
        )
        
        tps.fit(self.X, self.Y_outliers)
        history = tps.get_iteration_history()
        
        # Should converge within max_iterations
        self.assertLessEqual(len(history), 100, "Should not exceed max_iterations")
        
        # Final parameter change should be below threshold (with some tolerance)
        self.assertLess(history[-1]['parameter_change'], 1e-5, 
                       "Should converge below threshold")

    def test_parameter_validation(self):
        """Test parameter validation"""
        # Valid parameters should work
        tps = ThinPlateSpline(
            alpha=0.1,
            order=2,
            robust_fitting=True,
            loss_function="huber",
            max_iterations=50,
            convergence_threshold=1e-6,
            huber_threshold=1.345,
            tukey_c=4.685
        )
        tps.fit(self.X, self.Y_clean)
        
        # Invalid loss function should raise error
        with self.assertRaises(ValueError):
            tps_invalid = ThinPlateSpline(
                alpha=0.1,
                order=2,
                robust_fitting=True,
                loss_function="invalid_loss"
            )
            tps_invalid.fit(self.X, self.Y_clean)

    def test_robust_vs_standard_performance(self):
        """Test that robust fitting improves performance with outliers"""
        # Standard fitting
        tps_standard = ThinPlateSpline(alpha=0.1, order=2)
        tps_standard.fit(self.X, self.Y_outliers)
        Y_pred_standard = tps_standard.transform(self.X)
        
        # Robust fitting
        tps_robust = ThinPlateSpline(
            alpha=0.1,
            order=2,
            robust_fitting=True,
            loss_function="huber",
            max_iterations=20
        )
        tps_robust.fit(self.X, self.Y_outliers)
        Y_pred_robust = tps_robust.transform(self.X)
        
        # Compute MSE against clean data
        mse_standard = torch.mean((Y_pred_standard - self.Y_clean)**2).item()
        mse_robust = torch.mean((Y_pred_robust - self.Y_clean)**2).item()
        
        # Robust fitting should perform better (lower MSE)
        self.assertLess(mse_robust, mse_standard, 
                       "Robust fitting should have lower MSE with outliers")

    def test_iteration_history_structure(self):
        """Test iteration history structure"""
        tps = ThinPlateSpline(
            alpha=0.1,
            order=2,
            robust_fitting=True,
            loss_function="huber",
            max_iterations=10
        )
        
        tps.fit(self.X, self.Y_outliers)
        history = tps.get_iteration_history()
        
        # Should have correct structure
        self.assertGreater(len(history), 0, "Should have iteration history")
        
        for i, iteration_info in enumerate(history):
            self.assertIn('iteration', iteration_info)
            self.assertIn('parameter_change', iteration_info)
            self.assertIn('max_residual', iteration_info)
            self.assertIn('mean_weight', iteration_info)
            
            self.assertEqual(iteration_info['iteration'], i + 1)
            self.assertIsInstance(iteration_info['parameter_change'], float)
            self.assertIsInstance(iteration_info['max_residual'], float)
            self.assertIsInstance(iteration_info['mean_weight'], float)

    def test_empty_iteration_history_when_disabled(self):
        """Test that iteration history is empty when robust_fitting=False"""
        tps = ThinPlateSpline(alpha=0.1, order=2, robust_fitting=False)
        tps.fit(self.X, self.Y_clean)
        
        history = tps.get_iteration_history()
        self.assertEqual(len(history), 0, "History should be empty when robust_fitting=False")

    def test_different_dimensions(self):
        """Test IRLS with different input/output dimensions"""
        # Test 1D input, 2D output
        X_1d = torch.randn(30, 1)
        Y_2d = torch.randn(30, 2)
        
        tps = ThinPlateSpline(
            alpha=0.1,
            order=2,
            robust_fitting=True,
            loss_function="huber",
            max_iterations=10
        )
        
        tps.fit(X_1d, Y_2d)
        Y_pred = tps.transform(X_1d)
        
        self.assertEqual(Y_pred.shape, Y_2d.shape, "Output shape should match input")

    def test_gpu_compatibility(self):
        """Test IRLS on GPU if available"""
        if not torch.cuda.is_available():
            self.skipTest("CUDA not available")
        
        device = torch.device("cuda")
        X_gpu = self.X.to(device)
        Y_gpu = self.Y_outliers.to(device)
        
        tps = ThinPlateSpline(
            alpha=0.1,
            order=2,
            device=device,
            robust_fitting=True,
            loss_function="huber",
            max_iterations=10
        )
        
        tps.fit(X_gpu, Y_gpu)
        Y_pred = tps.transform(X_gpu)
        
        self.assertEqual(Y_pred.device.type, device.type, "Output should be on same device type")

    def test_outlier_analysis(self):
        """Test detailed outlier analysis functionality"""
        tps_robust = ThinPlateSpline(
            alpha=0.1,
            order=2,
            robust_fitting=True,
            loss_function="huber",
            max_iterations=20
        )
        
        # Test new API: fit with outlier info
        tps_robust, analysis = tps_robust.fit(self.X, self.Y_outliers, return_outlier_info=True)
        
        # Check structure
        required_keys = ['weights', 'residuals', 'outlier_mask', 'outlier_indices', 
                        'outlier_count', 'outlier_ratio', 'weight_stats', 'residual_stats', 
                        'outlier_info', 'threshold_used', 'loss_function']
        
        for key in required_keys:
            self.assertIn(key, analysis, f"Analysis should contain {key}")
        
        # Check data types and shapes
        self.assertEqual(analysis['weights'].shape, self.Y_outliers.shape)
        self.assertEqual(analysis['residuals'].shape, self.Y_outliers.shape)
        self.assertEqual(len(analysis['outlier_mask']), len(self.X))
        self.assertIsInstance(analysis['outlier_indices'], list)
        self.assertIsInstance(analysis['outlier_count'], int)
        self.assertIsInstance(analysis['outlier_ratio'], float)
        
        # Check statistics
        weight_stats = analysis['weight_stats']
        self.assertIn('mean', weight_stats)
        self.assertIn('std', weight_stats)
        self.assertIn('min', weight_stats)
        self.assertIn('max', weight_stats)
        
        # Check outlier info
        for outlier_data in analysis['outlier_info']:
            required_outlier_keys = ['index', 'coordinates', 'observed_value', 
                                   'predicted_value', 'residual', 'weight', 'mean_weight']
            for key in required_outlier_keys:
                self.assertIn(key, outlier_data, f"Outlier data should contain {key}")

    def test_fitting_summary(self):
        """Test fitting summary functionality"""
        tps_robust = ThinPlateSpline(
            alpha=0.1,
            order=2,
            robust_fitting=True,
            loss_function="huber",
            max_iterations=20
        )
        
        tps_robust.fit(self.X, self.Y_outliers)
        summary = tps_robust.get_fitting_summary()
        
        # Check structure
        required_keys = ['robust_fitting', 'loss_function', 'converged', 'iterations',
                        'final_param_change', 'convergence_threshold', 'max_iterations',
                        'model_parameters', 'iteration_history', 'data_shape']
        
        for key in required_keys:
            self.assertIn(key, summary, f"Summary should contain {key}")
        
        # Check values
        self.assertTrue(summary['robust_fitting'])
        self.assertEqual(summary['loss_function'], 'huber')
        self.assertIsInstance(summary['converged'], bool)
        self.assertIsInstance(summary['iterations'], int)
        self.assertIsInstance(summary['final_param_change'], float)
        
        # Check model parameters
        model_params = summary['model_parameters']
        self.assertEqual(model_params['alpha'], 0.1)
        self.assertEqual(model_params['order'], 2)
        self.assertEqual(model_params['huber_threshold'], 1.345)
        
        # Check data shape
        data_shape = summary['data_shape']
        self.assertEqual(data_shape['n_points'], len(self.X))
        self.assertEqual(data_shape['n_dimensions'], self.X.shape[1])
        self.assertEqual(data_shape['n_outputs'], self.Y_outliers.shape[1])

    def test_outlier_analysis_threshold(self):
        """Test outlier analysis with different thresholds"""
        tps_robust = ThinPlateSpline(
            alpha=0.1,
            order=2,
            robust_fitting=True,
            loss_function="huber",
            max_iterations=20
        )
        
        tps_robust.fit(self.X, self.Y_outliers)
        
        # Test different thresholds
        thresholds = [0.3, 0.5, 0.7]
        outlier_counts = []
        
        for threshold in thresholds:
            analysis = tps_robust.get_outlier_analysis(self.X, self.Y_outliers, outlier_threshold=threshold)
            outlier_counts.append(analysis['outlier_count'])
            self.assertEqual(analysis['threshold_used'], threshold)
        
        # Higher threshold should detect more outliers
        self.assertLessEqual(outlier_counts[0], outlier_counts[1])
        self.assertLessEqual(outlier_counts[1], outlier_counts[2])

    def test_fit_with_outlier_info(self):
        """Test new API: fit() with return_outlier_info=True"""
        tps_robust = ThinPlateSpline(
            alpha=0.1,
            order=2,
            robust_fitting=True,
            loss_function="huber",
            max_iterations=20
        )
        
        # Test new API
        tps_robust, analysis = tps_robust.fit(self.X, self.Y_outliers, return_outlier_info=True)
        
        # Should return fitted model and analysis
        self.assertTrue(tps_robust._fitted)
        self.assertIsInstance(analysis, dict)
        
        # Analysis should have expected structure
        required_keys = ['weights', 'residuals', 'outlier_mask', 'outlier_indices', 
                        'outlier_count', 'outlier_ratio', 'weight_stats', 'residual_stats', 
                        'outlier_info', 'threshold_used', 'loss_function']
        
        for key in required_keys:
            self.assertIn(key, analysis, f"Analysis should contain {key}")
        
        # Test backward compatibility: fit() without return_outlier_info
        tps_standard = ThinPlateSpline(alpha=0.1, order=2, robust_fitting=False)
        result = tps_standard.fit(self.X, self.Y_outliers)
        self.assertIsInstance(result, ThinPlateSpline)
        self.assertTrue(result._fitted)

    def test_analysis_with_standard_fitting(self):
        """Test analysis methods with standard (non-robust) fitting"""
        tps_standard = ThinPlateSpline(alpha=0.1, order=2, robust_fitting=False)
        tps_standard.fit(self.X, self.Y_outliers)
        
        # Should still work but with different behavior
        analysis = tps_standard.get_outlier_analysis(self.X, self.Y_outliers)
        summary = tps_standard.get_fitting_summary()
        
        # Check that loss function is 'none' for standard fitting
        self.assertEqual(analysis['loss_function'], 'none')
        self.assertEqual(summary['loss_function'], 'none')
        self.assertFalse(summary['robust_fitting'])
        
        # Should have no iteration history
        self.assertEqual(len(summary['iteration_history']), 0)


class TestRobustLossFunctions(unittest.TestCase):
    """Test robust loss function implementations"""

    def test_huber_weights(self):
        """Test Huber weight computation"""
        tps = ThinPlateSpline(robust_fitting=True, loss_function="huber", huber_threshold=1.0)
        
        # Test with different residual values
        residuals = torch.tensor([0.5, 1.0, 2.0, 5.0])
        weights = tps._compute_robust_weights(residuals)
        
        # Huber weights should be min(1, threshold/|r|)
        expected = torch.tensor([1.0, 1.0, 0.5, 0.2])
        torch.testing.assert_close(weights, expected, rtol=1e-6, atol=1e-6)

    def test_tukey_weights(self):
        """Test Tukey weight computation"""
        tps = ThinPlateSpline(robust_fitting=True, loss_function="tukey", tukey_c=2.0)
        
        residuals = torch.tensor([0.5, 1.0, 2.0, 3.0])
        weights = tps._compute_robust_weights(residuals)
        
        # Tukey weights should be (1-(r/c)^2)^2 for |r| <= c, else 0
        expected = torch.tensor([0.8789, 0.5625, 0.0, 0.0])  # (1-(r/2)^2)^2
        torch.testing.assert_close(weights, expected, rtol=1e-5, atol=1e-5)

    def test_cauchy_weights(self):
        """Test Cauchy weight computation"""
        tps = ThinPlateSpline(robust_fitting=True, loss_function="cauchy")
        
        residuals = torch.tensor([0.0, 1.0, 2.0])
        weights = tps._compute_robust_weights(residuals)
        
        # Cauchy weights should be 1/(1+r^2)
        expected = torch.tensor([1.0, 0.5, 0.2])
        torch.testing.assert_close(weights, expected, rtol=1e-6, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
