#!/usr/bin/env python3
"""
RANSAC Demo for Thin Plate Spline Outlier Rejection

This script demonstrates the RANSAC (Random Sample Consensus) robust fitting
method for Thin Plate Splines, comparing it with standard least squares and
other robust methods.
"""

import time

import matplotlib.pyplot as plt
import numpy as np
import torch

from torch_tps import ThinPlateSpline


def generate_test_data(n_points=100, n_outliers=20, noise_level=0.1, outlier_magnitude=3.0):
    """Generate test data with known outliers"""
    torch.manual_seed(42)
    
    # Generate random points to avoid singularity issues
    X = torch.randn(n_points, 2) * 2.0  # Random points in [-4, 4] range
    
    # True function: sin(x) + cos(y)
    Y_true = torch.sin(X[:, 0:1]) + torch.cos(X[:, 1:2])
    
    # Add noise
    Y_noisy = Y_true + noise_level * torch.randn(n_points, 1)
    
    # Add outliers
    Y_with_outliers = Y_noisy.clone()
    outlier_indices = torch.randperm(n_points)[:n_outliers]
    Y_with_outliers[outlier_indices] += outlier_magnitude * torch.randn(n_outliers, 1)
    
    return X, Y_true, Y_noisy, Y_with_outliers, outlier_indices


def compare_ransac_methods():
    """Compare RANSAC with other fitting methods"""
    print("=== RANSAC vs Other Methods Comparison ===")
    
    # Generate test data
    X, Y_true, Y_noisy, Y_with_outliers, true_outlier_indices = generate_test_data(
        n_points=80, n_outliers=15, noise_level=0.1, outlier_magnitude=2.5
    )
    
    print(f"Data points: {X.shape[0]}")
    print(f"True outliers: {len(true_outlier_indices)}")
    print(f"True outlier indices: {true_outlier_indices.tolist()}")
    
    # Define methods to compare
    methods = {
        'Standard': ThinPlateSpline(alpha=0.1, order=2, robust_fitting=False),
        'Huber IRLS': ThinPlateSpline(
            alpha=0.1, order=2, robust_fitting=True, 
            loss_function="huber", max_iterations=30
        ),
        'Tukey IRLS': ThinPlateSpline(
            alpha=0.1, order=2, robust_fitting=True, 
            loss_function="tukey", max_iterations=30
        ),
        'RANSAC (strict)': ThinPlateSpline(
            alpha=0.1, order=2, robust_fitting=True, 
            loss_function="ransac", ransac_max_iterations=200,
            ransac_threshold=0.5, ransac_min_samples=8
        ),
        'RANSAC (loose)': ThinPlateSpline(
            alpha=0.1, order=2, robust_fitting=True, 
            loss_function="ransac", ransac_max_iterations=200,
            ransac_threshold=1.0, ransac_min_samples=6
        )
    }
    
    results = {}
    
    for method_name, tps in methods.items():
        print(f"\nFitting with {method_name}...")
        
        # Fit the model
        tps.fit(X, Y_with_outliers)
        Y_pred = tps.transform(X)
        
        # Calculate performance metrics
        mse = torch.mean((Y_pred - Y_true) ** 2).item()
        mse_outliers = torch.mean((Y_pred - Y_with_outliers) ** 2).item()
        
        # Get outlier analysis if available
        outlier_count = 0
        outlier_ratio = 0.0
        iterations = 0
        
        if tps.robust_fitting:
            if tps.loss_function == "ransac":
                history = tps.get_iteration_history()
                iterations = len(history)
                if history:
                    # Get best iteration info
                    best_iter = max(history, key=lambda x: x['inlier_count'])
                    outlier_count = X.shape[0] - best_iter['inlier_count']
                    outlier_ratio = outlier_count / X.shape[0]
            else:
                history = tps.get_iteration_history()
                iterations = len(history)
                analysis = tps.get_outlier_analysis(X, Y_with_outliers)
                outlier_count = analysis['outlier_count']
                outlier_ratio = analysis['outlier_ratio']
        
        results[method_name] = {
            'mse_true': mse,
            'mse_outliers': mse_outliers,
            'outlier_count': outlier_count,
            'outlier_ratio': outlier_ratio,
            'iterations': iterations,
            'Y_pred': Y_pred
        }
        
        print(f"  MSE (vs true): {mse:.4f}")
        print(f"  MSE (vs noisy): {mse_outliers:.4f}")
        print(f"  Detected outliers: {outlier_count}")
        print(f"  Outlier ratio: {outlier_ratio:.2%}")
        print(f"  Iterations: {iterations}")
    
    return results, X, Y_true, Y_with_outliers, true_outlier_indices


def demonstrate_ransac_parameters():
    """Demonstrate different RANSAC parameter settings"""
    print("\n=== RANSAC Parameter Sensitivity ===")
    
    X, Y_true, Y_noisy, Y_with_outliers, true_outlier_indices = generate_test_data(
        n_points=60, n_outliers=12, noise_level=0.1, outlier_magnitude=2.0
    )
    
    # Test different threshold values
    thresholds = [0.3, 0.5, 0.8, 1.2, 1.5]
    
    print(f"Testing different RANSAC thresholds on {len(true_outlier_indices)} true outliers:")
    
    for threshold in thresholds:
        tps = ThinPlateSpline(
            alpha=0.1, order=2, robust_fitting=True, 
            loss_function="ransac", ransac_max_iterations=100,
            ransac_threshold=threshold, ransac_min_samples=8
        )
        
        tps.fit(X, Y_with_outliers)
        history = tps.get_iteration_history()
        
        if history:
            best_iter = max(history, key=lambda x: x['inlier_count'])
            detected_outliers = X.shape[0] - best_iter['inlier_count']
            inlier_ratio = best_iter['inlier_ratio']
            
            print(f"  Threshold {threshold:.1f}: {detected_outliers} outliers detected, "
                  f"{inlier_ratio:.2%} inliers, {len(history)} iterations")
        else:
            print(f"  Threshold {threshold:.1f}: No iterations completed")


def demonstrate_ransac_iteration_process():
    """Show the RANSAC iteration process in detail"""
    print("\n=== RANSAC Iteration Process ===")
    
    X, Y_true, Y_noisy, Y_with_outliers, true_outlier_indices = generate_test_data(
        n_points=40, n_outliers=8, noise_level=0.1, outlier_magnitude=2.0
    )
    
    tps = ThinPlateSpline(
        alpha=0.1, order=2, robust_fitting=True, 
        loss_function="ransac", ransac_max_iterations=50,
        ransac_threshold=0.6, ransac_min_samples=6
    )
    
    tps.fit(X, Y_with_outliers)
    history = tps.get_iteration_history()
    
    print(f"RANSAC completed {len(history)} iterations")
    print(f"True outliers: {len(true_outlier_indices)}")
    
    if history:
        # Show best iterations
        best_iterations = sorted(history, key=lambda x: x['inlier_count'], reverse=True)[:5]
        
        print("\nTop 5 iterations by inlier count:")
        for i, iter_info in enumerate(best_iterations):
            print(f"  {i+1}. Iteration {iter_info['iteration']}: "
                  f"{iter_info['inlier_count']} inliers ({iter_info['inlier_ratio']:.2%}), "
                  f"max_residual={iter_info['max_residual']:.3f}")
        
        # Show final result
        final_iter = max(history, key=lambda x: x['inlier_count'])
        print(f"\nBest model: {final_iter['inlier_count']} inliers, "
              f"{X.shape[0] - final_iter['inlier_count']} outliers detected")


def timing_comparison():
    """Compare timing performance of different methods on larger datasets"""
    print("\n=== Timing Performance Comparison ===")
    
    # Generate larger dataset
    n_points = 1000
    n_outliers = 150  # 15% outliers
    noise_level = 0.1
    outlier_magnitude = 2.0
    
    print(f"Testing on {n_points} points with {n_outliers} outliers")
    print("Running each method 10 times for reliable timing...")
    
    # Define methods to test
    methods = {
        'Standard': ThinPlateSpline(alpha=0.1, order=2, robust_fitting=False),
        'Huber IRLS': ThinPlateSpline(
            alpha=0.1, order=2, robust_fitting=True, 
            loss_function="huber", max_iterations=30
        ),
        'Tukey IRLS': ThinPlateSpline(
            alpha=0.1, order=2, robust_fitting=True, 
            loss_function="tukey", max_iterations=30
        ),
        'RANSAC (fast)': ThinPlateSpline(
            alpha=0.1, order=2, robust_fitting=True, 
            loss_function="ransac", ransac_max_iterations=100,
            ransac_threshold=1.0, ransac_min_samples=10
        ),
        'RANSAC (thorough)': ThinPlateSpline(
            alpha=0.1, order=2, robust_fitting=True, 
            loss_function="ransac", ransac_max_iterations=500,
            ransac_threshold=0.8, ransac_min_samples=15
        )
    }
    
    timing_results = {}
    n_runs = 10
    
    for method_name, tps_template in methods.items():
        print(f"\nTesting {method_name}...")
        times = []
        
        for run in range(n_runs):
            # Generate fresh data for each run
            X, Y_true, Y_noisy, Y_with_outliers, _ = generate_test_data(
                n_points=n_points, n_outliers=n_outliers, 
                noise_level=noise_level, outlier_magnitude=outlier_magnitude
            )
            
            # Create fresh instance for each run
            tps = ThinPlateSpline(
                alpha=tps_template.alpha,
                order=tps_template.order,
                robust_fitting=tps_template.robust_fitting,
                loss_function=tps_template.loss_function,
                max_iterations=tps_template.max_iterations,
                ransac_max_iterations=tps_template.ransac_max_iterations,
                ransac_threshold=tps_template.ransac_threshold,
                ransac_min_samples=tps_template.ransac_min_samples
            )
            
            # Time the fitting
            start_time = time.time()
            tps.fit(X, Y_with_outliers)
            end_time = time.time()
            
            times.append(end_time - start_time)
            
            if run == 0:  # Get performance metrics from first run
                Y_pred = tps.transform(X)
                mse_true = torch.mean((Y_pred - Y_true) ** 2).item()
                
                outlier_count = 0
                if tps.robust_fitting:
                    if tps.loss_function == "ransac":
                        history = tps.get_iteration_history()
                        if history:
                            best_iter = max(history, key=lambda x: x['inlier_count'])
                            outlier_count = n_points - best_iter['inlier_count']
                    else:
                        analysis = tps.get_outlier_analysis(X, Y_with_outliers)
                        outlier_count = analysis['outlier_count']
        
        # Calculate timing statistics
        times = np.array(times)
        timing_results[method_name] = {
            'mean_time': np.mean(times),
            'std_time': np.std(times),
            'min_time': np.min(times),
            'max_time': np.max(times),
            'mse_true': mse_true,
            'outlier_count': outlier_count
        }
        
        print(f"  Mean time: {timing_results[method_name]['mean_time']:.3f}s ± {timing_results[method_name]['std_time']:.3f}s")
        print(f"  Range: {timing_results[method_name]['min_time']:.3f}s - {timing_results[method_name]['max_time']:.3f}s")
        print(f"  MSE (vs true): {timing_results[method_name]['mse_true']:.4f}")
        print(f"  Detected outliers: {timing_results[method_name]['outlier_count']}")
    
    # Create timing comparison plot
    print("\nCreating timing comparison visualization...")
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    
    # Timing comparison
    method_names = list(timing_results.keys())
    mean_times = [timing_results[method]['mean_time'] for method in method_names]
    std_times = [timing_results[method]['std_time'] for method in method_names]
    
    bars1 = ax1.bar(method_names, mean_times, yerr=std_times, 
                   color=['skyblue', 'lightgreen', 'lightcoral', 'gold', 'plum'], 
                   alpha=0.7, capsize=5)
    ax1.set_ylabel('Time (seconds)')
    ax1.set_title('Fitting Time Comparison\n(1000 points, 10 runs)')
    ax1.tick_params(axis='x', rotation=45)
    ax1.set_yscale('log')  # Log scale for better visualization
    
    # Add value labels on bars
    for bar, mean_time, std_time in zip(bars1, mean_times, std_times):
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() * 1.1,
                f'{mean_time:.2f}s\n±{std_time:.2f}s', 
                ha='center', va='bottom', fontsize=9)
    
    # Performance vs Time scatter plot
    mse_values = [timing_results[method]['mse_true'] for method in method_names]
    outlier_counts = [timing_results[method]['outlier_count'] for method in method_names]
    
    scatter = ax2.scatter(mean_times, mse_values, s=100, alpha=0.7, 
                        c=outlier_counts, cmap='viridis')
    
    # Add method labels
    for i, method in enumerate(method_names):
        ax2.annotate(method, (mean_times[i], mse_values[i]), 
                    xytext=(5, 5), textcoords='offset points', fontsize=9)
    
    ax2.set_xlabel('Mean Fitting Time (seconds)')
    ax2.set_ylabel('MSE vs True Function')
    ax2.set_title('Performance vs Speed Trade-off')
    ax2.set_xscale('log')
    ax2.set_yscale('log')
    ax2.grid(True, alpha=0.3)
    
    # Add colorbar for outlier count
    cbar = plt.colorbar(scatter, ax=ax2)
    cbar.set_label('Detected Outliers')
    
    plt.tight_layout()
    plt.show()
    
    # Print summary
    print("\n=== Timing Summary ===")
    fastest_method = min(timing_results.keys(), key=lambda x: timing_results[x]['mean_time'])
    best_accuracy = min(timing_results.keys(), key=lambda x: timing_results[x]['mse_true'])
    most_outliers = max(timing_results.keys(), key=lambda x: timing_results[x]['outlier_count'])
    
    print(f"Fastest method: {fastest_method} ({timing_results[fastest_method]['mean_time']:.3f}s)")
    print(f"Best accuracy: {best_accuracy} (MSE: {timing_results[best_accuracy]['mse_true']:.4f})")
    print(f"Most outlier detection: {most_outliers} ({timing_results[most_outliers]['outlier_count']} outliers)")
    
    return timing_results


def visualize_results(results, X, Y_true, Y_with_outliers, true_outlier_indices):
    """Create visualizations comparing different methods"""
    print("\nCreating visualizations...")
    
    # Extract data for plotting
    x_coords = X[:, 0].numpy()
    y_coords = X[:, 1].numpy()
    y_true_np = Y_true[:, 0].numpy()
    y_outliers_np = Y_with_outliers[:, 0].numpy()
    true_outlier_mask = np.zeros(len(X), dtype=bool)
    true_outlier_mask[true_outlier_indices] = True
    
    # Create figure with subplots for each method
    n_methods = len(results)
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    axes = axes.flatten()
    
    method_names = list(results.keys())
    
    for i, method_name in enumerate(method_names):
        if i >= 6:  # Limit to 6 subplots
            break
            
        ax = axes[i]
        Y_pred = results[method_name]['Y_pred'][:, 0].numpy()
        
        # Plot predictions vs true values
        scatter = ax.scatter(y_true_np, Y_pred, c=y_outliers_np, 
                           cmap='viridis', alpha=0.7, s=30)
        
        # Highlight true outliers
        ax.scatter(y_true_np[true_outlier_mask], Y_pred[true_outlier_mask], 
                  c='red', s=100, marker='x', label='True Outliers')
        
        # Perfect prediction line
        min_val = min(y_true_np.min(), Y_pred.min())
        max_val = max(y_true_np.max(), Y_pred.max())
        ax.plot([min_val, max_val], [min_val, max_val], 'k--', alpha=0.5)
        
        ax.set_xlabel('True Values')
        ax.set_ylabel('Predicted Values')
        ax.set_title(f'{method_name}\nMSE: {results[method_name]["mse_true"]:.4f}')
        ax.grid(True, alpha=0.3)
        
        if i == 0:
            ax.legend()
    
    # Remove unused subplots
    for i in range(len(method_names), 6):
        fig.delaxes(axes[i])
    
    plt.tight_layout()
    plt.show()
    
    # Create a summary comparison plot
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    
    # MSE comparison
    methods = list(results.keys())
    mse_values = [results[method]['mse_true'] for method in methods]
    outlier_counts = [results[method]['outlier_count'] for method in methods]
    
    bars1 = ax1.bar(methods, mse_values, color='skyblue', alpha=0.7)
    ax1.set_ylabel('MSE (vs True Function)')
    ax1.set_title('Prediction Accuracy')
    ax1.tick_params(axis='x', rotation=45)
    
    # Add value labels on bars
    for bar, value in zip(bars1, mse_values):
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.001,
                f'{value:.3f}', ha='center', va='bottom')
    
    # Outlier detection comparison
    bars2 = ax2.bar(methods, outlier_counts, color='lightcoral', alpha=0.7)
    ax2.set_ylabel('Detected Outliers')
    ax2.set_title('Outlier Detection')
    ax2.tick_params(axis='x', rotation=45)
    
    # Add true outlier count line
    ax2.axhline(y=len(true_outlier_indices), color='red', linestyle='--', 
               label=f'True Outliers ({len(true_outlier_indices)})')
    ax2.legend()
    
    # Add value labels on bars
    for bar, value in zip(bars2, outlier_counts):
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1,
                f'{value}', ha='center', va='bottom')
    
    plt.tight_layout()
    plt.show()


def main():
    """Main demo function"""
    print("RANSAC Demo for Thin Plate Spline")
    print("=" * 50)
    
    # Compare RANSAC with other methods
    results, X, Y_true, Y_with_outliers, true_outlier_indices = compare_ransac_methods()
    
    # Demonstrate parameter sensitivity
    demonstrate_ransac_parameters()
    
    # Show iteration process
    demonstrate_ransac_iteration_process()
    
    # Timing performance comparison
    timing_results = timing_comparison()
    
    # Create visualizations
    visualize_results(results, X, Y_true, Y_with_outliers, true_outlier_indices)
    
    print("\nDemo completed!")
    print("\nKey Insights:")
    print("- RANSAC can be very effective for outlier rejection")
    print("- Threshold parameter significantly affects outlier detection")
    print("- RANSAC may require more iterations than IRLS methods")
    print("- Different methods work better for different outlier patterns")
    print("- Timing performance varies significantly between methods")


if __name__ == "__main__":
    main()
