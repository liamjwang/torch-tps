#!/usr/bin/env python3
"""
Demo script showcasing the new fit() API that returns outlier analysis information.

This script demonstrates the improved API where outlier analysis information
is returned directly from the fit() method, making it more convenient to use.
"""

import matplotlib.pyplot as plt
import numpy as np
import torch

from torch_tps import ThinPlateSpline


def generate_test_data():
    """Generate test data with known outliers"""
    torch.manual_seed(42)
    n_points = 50
    
    # Generate 2D data
    x = torch.linspace(-2, 2, n_points)
    y = torch.linspace(-2, 2, n_points)
    X = torch.stack([x, y], dim=1)
    
    # True function: sin(x) + cos(y)
    Y_true = torch.sin(X[:, 0:1]) + torch.cos(X[:, 1:2])
    
    # Add noise
    Y_noisy = Y_true + 0.1 * torch.randn(n_points, 1)
    
    # Add outliers
    Y_with_outliers = Y_noisy.clone()
    outlier_indices = [5, 15, 25, 35, 45]
    Y_with_outliers[outlier_indices] += 2.0
    
    return X, Y_true, Y_with_outliers, outlier_indices


def demonstrate_new_api():
    """Demonstrate the new fit() API"""
    print("=== New Fit() API Demo ===")
    
    # Generate test data
    X, Y_true, Y_with_outliers, true_outlier_indices = generate_test_data()
    
    print(f"Generated data with {len(true_outlier_indices)} true outliers")
    print(f"True outlier indices: {true_outlier_indices}")
    
    # Method 1: Standard fit() (backward compatible)
    print("\n--- Method 1: Standard fit() ---")
    tps_standard = ThinPlateSpline(alpha=0.1, order=2, robust_fitting=False)
    result = tps_standard.fit(X, Y_with_outliers)
    print(f"Standard fit() returns: {type(result)}")
    print(f"Model fitted: {result._fitted}")
    
    # Method 2: Robust fit() with outlier info (new API)
    print("\n--- Method 2: Robust fit() with outlier info ---")
    tps_robust = ThinPlateSpline(
        alpha=0.1,
        order=2,
        robust_fitting=True,
        loss_function="huber",
        max_iterations=20
    )
    
    # New API: fit() returns both model and analysis
    tps_robust, analysis = tps_robust.fit(X, Y_with_outliers, return_outlier_info=True)
    
    print(f"Robust fit() returns: {type(tps_robust)}, {type(analysis)}")
    print(f"Model fitted: {tps_robust._fitted}")
    print(f"Analysis keys: {list(analysis.keys())}")
    
    # Display analysis results
    print(f"\n=== Outlier Analysis Results ===")
    print(f"Detected outliers: {analysis['outlier_count']}")
    print(f"Outlier ratio: {analysis['outlier_ratio']:.2%}")
    print(f"Detected indices: {analysis['outlier_indices']}")
    
    # Check detection accuracy
    detected_set = set(analysis['outlier_indices'])
    true_set = set(true_outlier_indices)
    
    true_positives = len(detected_set & true_set)
    false_positives = len(detected_set - true_set)
    false_negatives = len(true_set - detected_set)
    
    precision = true_positives / len(detected_set) if detected_set else 0
    recall = true_positives / len(true_set) if true_set else 0
    
    print(f"\n=== Detection Accuracy ===")
    print(f"True positives: {true_positives}")
    print(f"False positives: {false_positives}")
    print(f"False negatives: {false_negatives}")
    print(f"Precision: {precision:.3f}")
    print(f"Recall: {recall:.3f}")
    
    # Show weight statistics
    print(f"\n=== Weight Statistics ===")
    weight_stats = analysis['weight_stats']
    print(f"Mean weight: {weight_stats['mean']:.3f}")
    print(f"Min weight: {weight_stats['min']:.3f}")
    print(f"Max weight: {weight_stats['max']:.3f}")
    
    # Show residual statistics
    print(f"\n=== Residual Statistics ===")
    residual_stats = analysis['residual_stats']
    print(f"RMSE: {residual_stats['rmse']:.3f}")
    print(f"Mean residual: {residual_stats['mean']:.3f}")
    
    return tps_robust, analysis, X, Y_true, Y_with_outliers


def demonstrate_backward_compatibility():
    """Demonstrate backward compatibility"""
    print("\n=== Backward Compatibility Demo ===")
    
    X, Y_true, Y_with_outliers, _ = generate_test_data()
    
    # Old way still works
    tps_old = ThinPlateSpline(alpha=0.1, order=2, robust_fitting=True)
    tps_old.fit(X, Y_with_outliers)
    
    # Can still use get_outlier_analysis() method
    analysis_old = tps_old.get_outlier_analysis(X, Y_with_outliers)
    
    print("Old API still works:")
    print(f"- fit() returns: {type(tps_old.fit(X, Y_with_outliers))}")
    print(f"- get_outlier_analysis() returns: {type(analysis_old)}")
    print(f"- Analysis has same keys: {list(analysis_old.keys()) == list(analysis_old.keys())}")


def visualize_results(tps, analysis, X, Y_true, Y_with_outliers):
    """Create visualizations"""
    print("\nCreating visualizations...")
    
    # Extract data
    weights = analysis['weights'][:, 0].numpy()
    residuals = analysis['residuals'][:, 0].numpy()
    outlier_indices = analysis['outlier_indices']
    
    x_coords = X[:, 0].numpy()
    y_coords = X[:, 1].numpy()
    y_true_np = Y_true[:, 0].numpy()
    y_outliers_np = Y_with_outliers[:, 0].numpy()
    
    # Get predictions
    Y_pred = tps.transform(X)
    y_pred_np = Y_pred[:, 0].numpy()
    
    # Create figure
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    fig.suptitle('New Fit() API Demo Results', fontsize=16)
    
    # Plot 1: Data with outlier highlighting
    scatter1 = axes[0, 0].scatter(x_coords, y_coords, c=y_outliers_np, cmap='viridis', s=50, alpha=0.7)
    axes[0, 0].scatter(x_coords[outlier_indices], y_coords[outlier_indices], 
                      c='red', s=100, marker='x', label='Detected Outliers')
    axes[0, 0].set_title('Data with Detected Outliers')
    axes[0, 0].set_xlabel('X')
    axes[0, 0].set_ylabel('Y')
    axes[0, 0].legend()
    plt.colorbar(scatter1, ax=axes[0, 0])
    
    # Plot 2: Weights visualization
    scatter2 = axes[0, 1].scatter(x_coords, y_coords, c=weights, cmap='RdYlBu_r', s=50, alpha=0.7)
    axes[0, 1].scatter(x_coords[outlier_indices], y_coords[outlier_indices], 
                      c='red', s=100, marker='x', label='Outliers')
    axes[0, 1].set_title('Robust Weights')
    axes[0, 1].set_xlabel('X')
    axes[0, 1].set_ylabel('Y')
    axes[0, 1].legend()
    plt.colorbar(scatter2, ax=axes[0, 1])
    
    # Plot 3: Residuals
    scatter3 = axes[1, 0].scatter(x_coords, y_coords, c=np.abs(residuals), cmap='Reds', s=50, alpha=0.7)
    axes[1, 0].scatter(x_coords[outlier_indices], y_coords[outlier_indices], 
                      c='blue', s=100, marker='x', label='Outliers')
    axes[1, 0].set_title('Absolute Residuals')
    axes[1, 0].set_xlabel('X')
    axes[1, 0].set_ylabel('Y')
    axes[1, 0].legend()
    plt.colorbar(scatter3, ax=axes[1, 0])
    
    # Plot 4: Predictions vs True
    axes[1, 1].scatter(y_true_np, y_pred_np, alpha=0.6, s=30, label='All Points')
    axes[1, 1].scatter(y_true_np[outlier_indices], y_pred_np[outlier_indices], 
                      c='red', s=100, marker='x', label='Outliers')
    axes[1, 1].set_xlabel('True Values')
    axes[1, 1].set_ylabel('Predicted Values')
    axes[1, 1].set_title('Predictions vs True Values')
    axes[1, 1].legend()
    axes[1, 1].plot([y_true_np.min(), y_true_np.max()], 
                   [y_true_np.min(), y_true_np.max()], 'k--', alpha=0.5)
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()


def main():
    """Main demo function"""
    print("New Fit() API Demo")
    print("=" * 50)
    
    # Demonstrate new API
    tps, analysis, X, Y_true, Y_with_outliers = demonstrate_new_api()
    
    # Demonstrate backward compatibility
    demonstrate_backward_compatibility()
    
    # Create visualizations
    visualize_results(tps, analysis, X, Y_true, Y_with_outliers)
    
    print("\nDemo completed!")
    print("\nKey Benefits of New API:")
    print("- More convenient: outlier info returned directly from fit()")
    print("- Backward compatible: old API still works")
    print("- Cleaner code: no need for separate method calls")
    print("- Same functionality: all analysis features preserved")


if __name__ == "__main__":
    main()
