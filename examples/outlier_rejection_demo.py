#!/usr/bin/env python3
"""
Demo script showcasing outlier rejection capabilities of IRLS-enabled Thin Plate Spline.

This script demonstrates how robust fitting can handle outliers in spline interpolation
and compares the performance with standard least squares fitting.
"""

import torch
import matplotlib.pyplot as plt
import numpy as np
from torch_tps import ThinPlateSpline


def generate_test_data(n_points=100, n_outliers=10, noise_level=0.1, outlier_magnitude=3.0):
    """Generate test data with known outliers"""
    torch.manual_seed(42)
    
    # Generate clean underlying function: sin(x) + cos(y)
    x = torch.linspace(-3, 3, n_points)
    y = torch.linspace(-3, 3, n_points)
    X = torch.stack([x, y], dim=1)
    
    # True function: sin(x) + cos(y)
    Y_true = torch.sin(X[:, 0:1]) + torch.cos(X[:, 1:2])
    
    # Add noise
    Y_noisy = Y_true + noise_level * torch.randn(n_points, 1)
    
    # Add outliers
    Y_with_outliers = Y_noisy.clone()
    outlier_indices = torch.randperm(n_points)[:n_outliers]
    Y_with_outliers[outlier_indices] += outlier_magnitude * torch.randn(n_outliers, 1)
    
    return X, Y_true, Y_noisy, Y_with_outliers, outlier_indices


def compare_fitting_methods():
    """Compare standard vs robust fitting on data with outliers"""
    print("=== Outlier Rejection Demo ===")
    print("Generating test data with outliers...")
    
    # Generate test data
    X, Y_true, Y_noisy, Y_with_outliers, outlier_indices = generate_test_data(
        n_points=80, n_outliers=15, noise_level=0.1, outlier_magnitude=2.5
    )
    
    print(f"Data points: {X.shape[0]}")
    print(f"Outliers: {len(outlier_indices)}")
    
    # Fit with standard method
    print("\nFitting with standard least squares...")
    tps_standard = ThinPlateSpline(alpha=0.1, order=2)
    tps_standard.fit(X, Y_with_outliers)
    Y_pred_standard = tps_standard.transform(X)
    
    # Fit with robust method (Huber)
    print("Fitting with robust method (Huber loss)...")
    tps_robust_huber = ThinPlateSpline(
        alpha=0.1,
        order=2,
        robust_fitting=True,
        loss_function="huber",
        max_iterations=30,
        huber_threshold=1.345
    )
    tps_robust_huber.fit(X, Y_with_outliers)
    Y_pred_huber = tps_robust_huber.transform(X)
    
    # Fit with robust method (Tukey)
    print("Fitting with robust method (Tukey loss)...")
    tps_robust_tukey = ThinPlateSpline(
        alpha=0.1,
        order=2,
        robust_fitting=True,
        loss_function="tukey",
        max_iterations=30,
        tukey_c=4.685
    )
    tps_robust_tukey.fit(X, Y_with_outliers)
    Y_pred_tukey = tps_robust_tukey.transform(X)
    
    # Compute performance metrics
    mse_standard = torch.mean((Y_pred_standard - Y_true)**2).item()
    mse_huber = torch.mean((Y_pred_huber - Y_true)**2).item()
    mse_tukey = torch.mean((Y_pred_tukey - Y_true)**2).item()
    
    print(f"\n=== Performance Results ===")
    print(f"Standard MSE:     {mse_standard:.6f}")
    print(f"Huber MSE:         {mse_huber:.6f}")
    print(f"Tukey MSE:         {mse_tukey:.6f}")
    print(f"Huber improvement: {(mse_standard - mse_huber) / mse_standard * 100:.1f}%")
    print(f"Tukey improvement: {(mse_standard - mse_tukey) / mse_standard * 100:.1f}%")
    
    # Get outlier weights
    weights_huber = tps_robust_huber.get_outlier_weights(X, Y_with_outliers)
    weights_tukey = tps_robust_tukey.get_outlier_weights(X, Y_with_outliers)
    
    print(f"\n=== Outlier Detection ===")
    print(f"Huber outlier weights (mean): {weights_huber[outlier_indices].mean().item():.3f}")
    print(f"Huber clean weights (mean):    {weights_huber.mean().item():.3f}")
    print(f"Tukey outlier weights (mean): {weights_tukey[outlier_indices].mean().item():.3f}")
    print(f"Tukey clean weights (mean):   {weights_tukey.mean().item():.3f}")
    
    # Get convergence info
    history_huber = tps_robust_huber.get_iteration_history()
    history_tukey = tps_robust_tukey.get_iteration_history()
    
    print(f"\n=== Convergence Info ===")
    print(f"Huber converged in {len(history_huber)} iterations")
    print(f"Tukey converged in {len(history_tukey)} iterations")
    
    return {
        'X': X,
        'Y_true': Y_true,
        'Y_with_outliers': Y_with_outliers,
        'outlier_indices': outlier_indices,
        'Y_pred_standard': Y_pred_standard,
        'Y_pred_huber': Y_pred_huber,
        'Y_pred_tukey': Y_pred_tukey,
        'weights_huber': weights_huber,
        'weights_tukey': weights_tukey,
        'history_huber': history_huber,
        'history_tukey': history_tukey
    }


def visualize_results(results):
    """Create visualizations of the results"""
    X = results['X']
    Y_true = results['Y_true']
    Y_with_outliers = results['Y_with_outliers']
    outlier_indices = results['outlier_indices']
    Y_pred_standard = results['Y_pred_standard']
    Y_pred_huber = results['Y_pred_huber']
    Y_pred_tukey = results['Y_pred_tukey']
    weights_huber = results['weights_huber']
    weights_tukey = results['weights_tukey']
    
    # Create figure with subplots
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    fig.suptitle('IRLS Outlier Rejection Demo', fontsize=16)
    
    # Extract coordinates for plotting
    x_coords = X[:, 0].numpy()
    y_coords = X[:, 1].numpy()
    z_true = Y_true[:, 0].numpy()
    z_outliers = Y_with_outliers[:, 0].numpy()
    z_pred_standard = Y_pred_standard[:, 0].numpy()
    z_pred_huber = Y_pred_huber[:, 0].numpy()
    z_pred_tukey = Y_pred_tukey[:, 0].numpy()
    
    # Plot 1: True function
    scatter1 = axes[0, 0].scatter(x_coords, y_coords, c=z_true, cmap='viridis', s=50)
    axes[0, 0].set_title('True Function')
    axes[0, 0].set_xlabel('X')
    axes[0, 0].set_ylabel('Y')
    plt.colorbar(scatter1, ax=axes[0, 0])
    
    # Plot 2: Data with outliers
    scatter2 = axes[0, 1].scatter(x_coords, y_coords, c=z_outliers, cmap='viridis', s=50)
    # Highlight outliers
    axes[0, 1].scatter(x_coords[outlier_indices], y_coords[outlier_indices], 
                      c='red', s=100, marker='x', label='Outliers')
    axes[0, 1].set_title('Data with Outliers')
    axes[0, 1].set_xlabel('X')
    axes[0, 1].set_ylabel('Y')
    axes[0, 1].legend()
    plt.colorbar(scatter2, ax=axes[0, 1])
    
    # Plot 3: Standard fitting
    scatter3 = axes[0, 2].scatter(x_coords, y_coords, c=z_pred_standard, cmap='viridis', s=50)
    axes[0, 2].set_title('Standard Fitting')
    axes[0, 2].set_xlabel('X')
    axes[0, 2].set_ylabel('Y')
    plt.colorbar(scatter3, ax=axes[0, 2])
    
    # Plot 4: Huber robust fitting
    scatter4 = axes[1, 0].scatter(x_coords, y_coords, c=z_pred_huber, cmap='viridis', s=50)
    axes[1, 0].set_title('Huber Robust Fitting')
    axes[1, 0].set_xlabel('X')
    axes[1, 0].set_ylabel('Y')
    plt.colorbar(scatter4, ax=axes[1, 0])
    
    # Plot 5: Tukey robust fitting
    scatter5 = axes[1, 1].scatter(x_coords, y_coords, c=z_pred_tukey, cmap='viridis', s=50)
    axes[1, 1].set_title('Tukey Robust Fitting')
    axes[1, 1].set_xlabel('X')
    axes[1, 1].set_ylabel('Y')
    plt.colorbar(scatter5, ax=axes[1, 1])
    
    # Plot 6: Weight comparison
    weights_huber_np = weights_huber[:, 0].numpy()
    weights_tukey_np = weights_tukey[:, 0].numpy()
    
    axes[1, 2].scatter(weights_huber_np, weights_tukey_np, alpha=0.7, s=50)
    axes[1, 2].scatter(weights_huber_np[outlier_indices], weights_tukey_np[outlier_indices], 
                      c='red', s=100, marker='x', label='Outliers')
    axes[1, 2].set_xlabel('Huber Weights')
    axes[1, 2].set_ylabel('Tukey Weights')
    axes[1, 2].set_title('Weight Comparison')
    axes[1, 2].legend()
    axes[1, 2].plot([0, 1], [0, 1], 'k--', alpha=0.5)
    
    plt.tight_layout()
    plt.show()


def plot_convergence_history(results):
    """Plot convergence history for robust methods"""
    history_huber = results['history_huber']
    history_tukey = results['history_tukey']
    
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    # Plot parameter change
    iterations_huber = [h['iteration'] for h in history_huber]
    param_change_huber = [h['parameter_change'] for h in history_huber]
    iterations_tukey = [h['iteration'] for h in history_tukey]
    param_change_tukey = [h['parameter_change'] for h in history_tukey]
    
    axes[0].semilogy(iterations_huber, param_change_huber, 'o-', label='Huber')
    axes[0].semilogy(iterations_tukey, param_change_tukey, 's-', label='Tukey')
    axes[0].set_xlabel('Iteration')
    axes[0].set_ylabel('Parameter Change')
    axes[0].set_title('Convergence History')
    axes[0].legend()
    axes[0].grid(True)
    
    # Plot mean weights
    mean_weight_huber = [h['mean_weight'] for h in history_huber]
    mean_weight_tukey = [h['mean_weight'] for h in history_tukey]
    
    axes[1].plot(iterations_huber, mean_weight_huber, 'o-', label='Huber')
    axes[1].plot(iterations_tukey, mean_weight_tukey, 's-', label='Tukey')
    axes[1].set_xlabel('Iteration')
    axes[1].set_ylabel('Mean Weight')
    axes[1].set_title('Mean Weight Evolution')
    axes[1].legend()
    axes[1].grid(True)
    
    plt.tight_layout()
    plt.show()


def main():
    """Main demo function"""
    print("IRLS Outlier Rejection Demo")
    print("=" * 50)
    
    # Run comparison
    results = compare_fitting_methods()
    
    # Create visualizations
    print("\nCreating visualizations...")
    visualize_results(results)
    plot_convergence_history(results)
    
    print("\nDemo completed! Check the plots to see the results.")


if __name__ == "__main__":
    main()
