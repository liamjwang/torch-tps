#!/usr/bin/env python3
"""
Demo script showcasing the detailed outlier analysis and fitting summary features.

This script demonstrates how to use the new analysis methods to get comprehensive
information about outliers, weights, and the fitting process.
"""

import json

import matplotlib.pyplot as plt
import numpy as np
import torch

from torch_tps import ThinPlateSpline


def generate_test_data_with_outliers():
    """Generate test data with known outliers for demonstration"""
    torch.manual_seed(42)
    n_points = 60
    
    # Generate 2D data
    x = torch.linspace(-3, 3, n_points)
    y = torch.linspace(-3, 3, n_points)
    X = torch.stack([x, y], dim=1)
    
    # True function: sin(x) + cos(y)
    Y_true = torch.sin(X[:, 0:1]) + torch.cos(X[:, 1:2])
    
    # Add noise
    Y_noisy = Y_true + 0.1 * torch.randn(n_points, 1)
    
    # Add different types of outliers
    Y_with_outliers = Y_noisy.clone()
    
    # Small outliers
    small_outliers = [5, 15, 25]
    Y_with_outliers[small_outliers] += 1.0
    
    # Large outliers
    large_outliers = [10, 30, 50]
    Y_with_outliers[large_outliers] += 3.0
    
    # Extreme outlier
    extreme_outlier = [40]
    Y_with_outliers[extreme_outlier] += 5.0
    
    outlier_indices = small_outliers + large_outliers + extreme_outlier
    
    return X, Y_true, Y_with_outliers, outlier_indices


def demonstrate_outlier_analysis():
    """Demonstrate the outlier analysis functionality"""
    print("=== Outlier Analysis Demo ===")
    
    # Generate test data
    X, Y_true, Y_with_outliers, true_outlier_indices = generate_test_data_with_outliers()
    
    print(f"Generated data with {len(true_outlier_indices)} true outliers")
    print(f"True outlier indices: {true_outlier_indices}")
    
    # Fit with robust method
    tps = ThinPlateSpline(
        alpha=0.1,
        order=2,
        robust_fitting=True,
        loss_function="huber",
        max_iterations=30
    )
    
    print("\nFitting with Huber robust method...")
    # Use new API: fit() returns both model and analysis
    tps, analysis = tps.fit(X, Y_with_outliers, return_outlier_info=True)
    
    # Print summary statistics
    print(f"\n=== Analysis Summary ===")
    print(f"Total points: {len(X)}")
    print(f"Detected outliers: {analysis['outlier_count']}")
    print(f"Outlier ratio: {analysis['outlier_ratio']:.2%}")
    print(f"Threshold used: {analysis['threshold_used']}")
    print(f"Loss function: {analysis['loss_function']}")
    
    # Print weight statistics
    print(f"\n=== Weight Statistics ===")
    weight_stats = analysis['weight_stats']
    print(f"Mean weight: {weight_stats['mean']:.3f}")
    print(f"Std weight: {weight_stats['std']:.3f}")
    print(f"Min weight: {weight_stats['min']:.3f}")
    print(f"Max weight: {weight_stats['max']:.3f}")
    print(f"Median weight: {weight_stats['median']:.3f}")
    print(f"Q25 weight: {weight_stats['q25']:.3f}")
    print(f"Q75 weight: {weight_stats['q75']:.3f}")
    
    # Print residual statistics
    print(f"\n=== Residual Statistics ===")
    residual_stats = analysis['residual_stats']
    print(f"Mean residual: {residual_stats['mean']:.3f}")
    print(f"Std residual: {residual_stats['std']:.3f}")
    print(f"RMSE: {residual_stats['rmse']:.3f}")
    print(f"Min residual: {residual_stats['min']:.3f}")
    print(f"Max residual: {residual_stats['max']:.3f}")
    
    # Print detected outliers
    print(f"\n=== Detected Outliers ===")
    detected_indices = analysis['outlier_indices']
    print(f"Detected outlier indices: {detected_indices}")
    
    # Check accuracy of detection
    true_positives = len(set(detected_indices) & set(true_outlier_indices))
    false_positives = len(set(detected_indices) - set(true_outlier_indices))
    false_negatives = len(set(true_outlier_indices) - set(detected_indices))
    
    precision = true_positives / len(detected_indices) if detected_indices else 0
    recall = true_positives / len(true_outlier_indices) if true_outlier_indices else 0
    
    print(f"\n=== Detection Accuracy ===")
    print(f"True positives: {true_positives}")
    print(f"False positives: {false_positives}")
    print(f"False negatives: {false_negatives}")
    print(f"Precision: {precision:.3f}")
    print(f"Recall: {recall:.3f}")
    
    # Print detailed outlier information
    print(f"\n=== Detailed Outlier Information ===")
    for i, outlier_data in enumerate(analysis['outlier_info'][:5]):  # Show first 5
        print(f"\nOutlier {i+1}:")
        print(f"  Index: {outlier_data['index']}")
        print(f"  Coordinates: [{outlier_data['coordinates'][0]:.3f}, {outlier_data['coordinates'][1]:.3f}]")
        print(f"  Observed value: {outlier_data['observed_value'][0]:.3f}")
        print(f"  Predicted value: {outlier_data['predicted_value'][0]:.3f}")
        print(f"  Residual: {outlier_data['residual'][0]:.3f}")
        print(f"  Weight: {outlier_data['weight'][0]:.3f}")
        print(f"  Mean weight: {outlier_data['mean_weight']:.3f}")
    
    if len(analysis['outlier_info']) > 5:
        print(f"\n... and {len(analysis['outlier_info']) - 5} more outliers")
    
    return analysis, tps


def demonstrate_fitting_summary():
    """Demonstrate the fitting summary functionality"""
    print("\n=== Fitting Summary Demo ===")
    
    # Generate test data
    X, Y_true, Y_with_outliers, _ = generate_test_data_with_outliers()
    
    # Fit with different methods
    methods = {
        'Standard': ThinPlateSpline(alpha=0.1, order=2, robust_fitting=False),
        'Huber': ThinPlateSpline(alpha=0.1, order=2, robust_fitting=True, loss_function='huber'),
        'Tukey': ThinPlateSpline(alpha=0.1, order=2, robust_fitting=True, loss_function='tukey'),
        'Cauchy': ThinPlateSpline(alpha=0.1, order=2, robust_fitting=True, loss_function='cauchy')
    }
    
    summaries = {}
    
    for method_name, tps in methods.items():
        print(f"\nFitting with {method_name} method...")
        # Use standard fit() for summary demo (no outlier info needed)
        tps.fit(X, Y_with_outliers)
        summary = tps.get_fitting_summary()
        summaries[method_name] = summary
        
        print(f"=== {method_name} Fitting Summary ===")
        print(f"Robust fitting: {summary['robust_fitting']}")
        print(f"Loss function: {summary['loss_function']}")
        print(f"Converged: {summary['converged']}")
        print(f"Iterations: {summary['iterations']}")
        print(f"Final parameter change: {summary['final_param_change']:.2e}")
        print(f"Convergence threshold: {summary['convergence_threshold']:.2e}")
        print(f"Max iterations: {summary['max_iterations']}")
        
        print(f"Data shape: {summary['data_shape']['n_points']} points, "
              f"{summary['data_shape']['n_dimensions']} dimensions, "
              f"{summary['data_shape']['n_outputs']} outputs")
        
        if summary['iteration_history']:
            print(f"Convergence history:")
            for i, iteration in enumerate(summary['iteration_history'][-3:]):  # Show last 3
                print(f"  Iteration {iteration['iteration']}: "
                      f"param_change={iteration['parameter_change']:.2e}, "
                      f"max_residual={iteration['max_residual']:.3f}, "
                      f"mean_weight={iteration['mean_weight']:.3f}")
    
    return summaries


def visualize_outlier_analysis(analysis, X, Y_true, Y_with_outliers):
    """Create visualizations of the outlier analysis"""
    print("\nCreating visualizations...")
    
    # Extract data
    weights = analysis['weights'][:, 0].numpy()
    residuals = analysis['residuals'][:, 0].numpy()
    outlier_mask = analysis['outlier_mask'].numpy()
    outlier_indices = analysis['outlier_indices']
    
    x_coords = X[:, 0].numpy()
    y_coords = X[:, 1].numpy()
    y_true_np = Y_true[:, 0].numpy()
    y_outliers_np = Y_with_outliers[:, 0].numpy()
    
    # Create figure
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    fig.suptitle('Outlier Analysis Visualization', fontsize=16)
    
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
    
    # Plot 4: Weight vs Residual scatter
    axes[1, 1].scatter(np.abs(residuals), weights, alpha=0.6, s=30, label='All Points')
    axes[1, 1].scatter(np.abs(residuals)[outlier_indices], weights[outlier_indices], 
                      c='red', s=100, marker='x', label='Outliers')
    axes[1, 1].set_xlabel('Absolute Residual')
    axes[1, 1].set_ylabel('Weight')
    axes[1, 1].set_title('Weight vs Residual')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()


def save_analysis_to_json(analysis, filename='outlier_analysis.json'):
    """Save analysis results to JSON file"""
    print(f"\nSaving analysis to {filename}...")
    
    # Convert tensors to lists for JSON serialization
    analysis_json = analysis.copy()
    analysis_json['weights'] = analysis['weights'].cpu().numpy().tolist()
    analysis_json['residuals'] = analysis['residuals'].cpu().numpy().tolist()
    analysis_json['outlier_mask'] = analysis['outlier_mask'].cpu().numpy().tolist()
    
    with open(filename, 'w') as f:
        json.dump(analysis_json, f, indent=2)
    
    print(f"Analysis saved to {filename}")


def main():
    """Main demo function"""
    print("Detailed Outlier Analysis Demo")
    print("=" * 50)
    
    # Demonstrate outlier analysis
    analysis, tps = demonstrate_outlier_analysis()
    
    # Demonstrate fitting summary
    summaries = demonstrate_fitting_summary()
    
    # Create visualizations
    X, Y_true, Y_with_outliers, _ = generate_test_data_with_outliers()
    visualize_outlier_analysis(analysis, X, Y_true, Y_with_outliers)
    
    # Save analysis to file
    save_analysis_to_json(analysis)
    
    print("\nDemo completed!")
    print("\nKey Features Demonstrated:")
    print("- Detailed outlier detection and analysis")
    print("- Comprehensive weight and residual statistics")
    print("- Fitting process summary and convergence info")
    print("- Visualization of outliers, weights, and residuals")
    print("- JSON export for further analysis")


if __name__ == "__main__":
    main()
