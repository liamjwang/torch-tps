#!/usr/bin/env python3
"""
Demo script comparing different robust loss functions in IRLS-enabled Thin Plate Spline.

This script demonstrates the behavior and performance characteristics of different
robust loss functions: Huber, Tukey (bisquare), and Cauchy.
"""

import torch
import matplotlib.pyplot as plt
import numpy as np
from torch_tps import ThinPlateSpline


def generate_outlier_scenarios():
    """Generate different types of outlier scenarios"""
    torch.manual_seed(42)
    
    scenarios = {}
    
    # Scenario 1: Few large outliers
    n_points = 60
    x = torch.linspace(-2, 2, n_points)
    y_true = torch.sin(x) + 0.1 * torch.randn(n_points)
    y_outliers = y_true.clone()
    outlier_indices = [10, 30, 50]
    y_outliers[outlier_indices] += 2.5
    
    scenarios['few_large'] = {
        'X': x.unsqueeze(1),
        'Y_true': y_true.unsqueeze(1),
        'Y_outliers': y_outliers.unsqueeze(1),
        'outlier_indices': outlier_indices,
        'description': 'Few Large Outliers'
    }
    
    # Scenario 2: Many small outliers
    n_points = 80
    x = torch.linspace(-2, 2, n_points)
    y_true = torch.sin(x) + 0.1 * torch.randn(n_points)
    y_outliers = y_true.clone()
    outlier_indices = list(range(5, n_points, 8))  # Every 8th point
    y_outliers[outlier_indices] += 0.8
    
    scenarios['many_small'] = {
        'X': x.unsqueeze(1),
        'Y_true': y_true.unsqueeze(1),
        'Y_outliers': y_outliers.unsqueeze(1),
        'outlier_indices': outlier_indices,
        'description': 'Many Small Outliers'
    }
    
    # Scenario 3: Extreme outliers
    n_points = 50
    x = torch.linspace(-2, 2, n_points)
    y_true = torch.sin(x) + 0.1 * torch.randn(n_points)
    y_outliers = y_true.clone()
    outlier_indices = [15, 35]
    y_outliers[outlier_indices] += 5.0
    
    scenarios['extreme'] = {
        'X': x.unsqueeze(1),
        'Y_true': y_true.unsqueeze(1),
        'Y_outliers': y_outliers.unsqueeze(1),
        'outlier_indices': outlier_indices,
        'description': 'Extreme Outliers'
    }
    
    return scenarios


def compare_loss_functions(scenario_data):
    """Compare different loss functions on a given scenario"""
    X = scenario_data['X']
    Y_true = scenario_data['Y_true']
    Y_outliers = scenario_data['Y_outliers']
    outlier_indices = scenario_data['outlier_indices']
    
    # Define loss functions to test
    loss_configs = [
        {'name': 'Standard', 'robust_fitting': False},
        {'name': 'Huber', 'robust_fitting': True, 'loss_function': 'huber', 'huber_threshold': 1.345},
        {'name': 'Tukey', 'robust_fitting': True, 'loss_function': 'tukey', 'tukey_c': 4.685},
        {'name': 'Cauchy', 'robust_fitting': True, 'loss_function': 'cauchy'},
    ]
    
    results = {}
    
    for config in loss_configs:
        print(f"Testing {config['name']} loss function...")
        
        # Create and fit model
        tps = ThinPlateSpline(alpha=0.1, order=2, max_iterations=30, **config)
        tps.fit(X, Y_outliers)
        
        # Get predictions
        Y_pred = tps.transform(X)
        
        # Compute metrics
        mse = torch.mean((Y_pred - Y_true)**2).item()
        mae = torch.mean(torch.abs(Y_pred - Y_true)).item()
        
        # Get weights if robust fitting
        weights = None
        history = []
        if config['robust_fitting']:
            weights = tps.get_outlier_weights(X, Y_outliers)
            history = tps.get_iteration_history()
            
            # Compute outlier detection metrics
            outlier_weights = weights[outlier_indices].mean().item()
            clean_weights = weights.mean().item()
            weight_ratio = outlier_weights / clean_weights if clean_weights > 0 else float('inf')
        else:
            outlier_weights = clean_weights = weight_ratio = float('nan')
        
        results[config['name']] = {
            'Y_pred': Y_pred,
            'weights': weights,
            'history': history,
            'mse': mse,
            'mae': mae,
            'outlier_weights': outlier_weights,
            'clean_weights': clean_weights,
            'weight_ratio': weight_ratio,
            'iterations': len(history)
        }
    
    return results


def plot_loss_function_comparison(scenario_data, results):
    """Plot comparison of different loss functions"""
    X = scenario_data['X']
    Y_true = scenario_data['Y_true']
    Y_outliers = scenario_data['Y_outliers']
    outlier_indices = scenario_data['outlier_indices']
    description = scenario_data['description']
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle(f'Loss Function Comparison: {description}', fontsize=16)
    
    # Plot 1: Data and predictions
    x_np = X[:, 0].numpy()
    y_true_np = Y_true[:, 0].numpy()
    y_outliers_np = Y_outliers[:, 0].numpy()
    
    axes[0, 0].plot(x_np, y_true_np, 'g-', label='True Function', linewidth=2)
    axes[0, 0].scatter(x_np, y_outliers_np, c='blue', alpha=0.6, s=30, label='Data')
    axes[0, 0].scatter(x_np[outlier_indices], y_outliers_np[outlier_indices], 
                      c='red', s=100, marker='x', label='Outliers')
    
    colors = ['orange', 'purple', 'brown']
    for i, (name, result) in enumerate(results.items()):
        if name != 'Standard':
            y_pred_np = result['Y_pred'][:, 0].numpy()
            axes[0, 0].plot(x_np, y_pred_np, color=colors[i], label=f'{name} Fit', linewidth=2)
    
    axes[0, 0].set_xlabel('X')
    axes[0, 0].set_ylabel('Y')
    axes[0, 0].set_title('Fitting Results')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # Plot 2: MSE comparison
    methods = list(results.keys())
    mse_values = [results[method]['mse'] for method in methods]
    
    bars = axes[0, 1].bar(methods, mse_values, color=['red', 'orange', 'purple', 'brown'])
    axes[0, 1].set_ylabel('Mean Squared Error')
    axes[0, 1].set_title('MSE Comparison')
    axes[0, 1].tick_params(axis='x', rotation=45)
    
    # Add value labels on bars
    for bar, value in zip(bars, mse_values):
        axes[0, 1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.001,
                       f'{value:.4f}', ha='center', va='bottom')
    
    # Plot 3: Weight comparison (only for robust methods)
    robust_methods = [name for name in methods if name != 'Standard']
    outlier_weights = [results[method]['outlier_weights'] for method in robust_methods]
    clean_weights = [results[method]['clean_weights'] for method in robust_methods]
    
    x_pos = np.arange(len(robust_methods))
    width = 0.35
    
    axes[1, 0].bar(x_pos - width/2, outlier_weights, width, label='Outlier Weights', alpha=0.8)
    axes[1, 0].bar(x_pos + width/2, clean_weights, width, label='Clean Weights', alpha=0.8)
    axes[1, 0].set_xlabel('Loss Function')
    axes[1, 0].set_ylabel('Mean Weight')
    axes[1, 0].set_title('Weight Comparison')
    axes[1, 0].set_xticks(x_pos)
    axes[1, 0].set_xticklabels(robust_methods)
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    
    # Plot 4: Convergence history
    for i, (name, result) in enumerate(results.items()):
        if result['history']:
            iterations = [h['iteration'] for h in result['history']]
            param_changes = [h['parameter_change'] for h in result['history']]
            axes[1, 1].semilogy(iterations, param_changes, 'o-', label=name, 
                              color=colors[i] if name != 'Standard' else 'red')
    
    axes[1, 1].set_xlabel('Iteration')
    axes[1, 1].set_ylabel('Parameter Change')
    axes[1, 1].set_title('Convergence History')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()


def plot_loss_function_characteristics():
    """Plot the characteristics of different loss functions"""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    # Plot weight functions
    r = torch.linspace(0, 5, 1000)
    
    # Huber weights
    huber_threshold = 1.345
    huber_weights = torch.minimum(torch.ones_like(r), huber_threshold / (r + 1e-8))
    
    # Tukey weights
    tukey_c = 4.685
    tukey_ratio = r / tukey_c
    tukey_weights = torch.where(tukey_ratio <= 1.0, (1 - tukey_ratio**2)**2, torch.zeros_like(r))
    
    # Cauchy weights
    cauchy_weights = 1.0 / (1.0 + r**2)
    
    axes[0].plot(r.numpy(), huber_weights.numpy(), label='Huber', linewidth=2)
    axes[0].plot(r.numpy(), tukey_weights.numpy(), label='Tukey', linewidth=2)
    axes[0].plot(r.numpy(), cauchy_weights.numpy(), label='Cauchy', linewidth=2)
    axes[0].set_xlabel('Residual Magnitude |r|')
    axes[0].set_ylabel('Weight w(r)')
    axes[0].set_title('Robust Weight Functions')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    axes[0].set_ylim(0, 1.1)
    
    # Plot loss functions (derivatives of weight functions)
    # For visualization, we'll plot -log(weight) as a proxy for loss
    huber_loss = -torch.log(huber_weights + 1e-8)
    tukey_loss = -torch.log(tukey_weights + 1e-8)
    cauchy_loss = -torch.log(cauchy_weights + 1e-8)
    
    axes[1].plot(r.numpy(), huber_loss.numpy(), label='Huber', linewidth=2)
    axes[1].plot(r.numpy(), tukey_loss.numpy(), label='Tukey', linewidth=2)
    axes[1].plot(r.numpy(), cauchy_loss.numpy(), label='Cauchy', linewidth=2)
    axes[1].set_xlabel('Residual Magnitude |r|')
    axes[1].set_ylabel('Loss (proxy)')
    axes[1].set_title('Loss Function Characteristics')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()


def print_performance_summary(scenario_name, results):
    """Print performance summary for a scenario"""
    print(f"\n=== {scenario_name} ===")
    print(f"{'Method':<10} {'MSE':<10} {'MAE':<10} {'Iterations':<12} {'Outlier Weight':<15} {'Weight Ratio':<12}")
    print("-" * 80)
    
    for name, result in results.items():
        iterations = result['iterations'] if result['iterations'] > 0 else 'N/A'
        outlier_weight = f"{result['outlier_weights']:.3f}" if not np.isnan(result['outlier_weights']) else 'N/A'
        weight_ratio = f"{result['weight_ratio']:.3f}" if not np.isnan(result['weight_ratio']) else 'N/A'
        
        print(f"{name:<10} {result['mse']:<10.6f} {result['mae']:<10.6f} {iterations:<12} {outlier_weight:<15} {weight_ratio:<12}")


def main():
    """Main demo function"""
    print("Loss Function Comparison Demo")
    print("=" * 50)
    
    # Generate scenarios
    scenarios = generate_outlier_scenarios()
    
    # Plot loss function characteristics
    print("Plotting loss function characteristics...")
    plot_loss_function_characteristics()
    
    # Test each scenario
    for scenario_name, scenario_data in scenarios.items():
        print(f"\nTesting scenario: {scenario_data['description']}")
        results = compare_loss_functions(scenario_data)
        print_performance_summary(scenario_data['description'], results)
        plot_loss_function_comparison(scenario_data, results)
    
    print("\nDemo completed!")
    print("\nKey Insights:")
    print("- Huber: Good balance of robustness and efficiency, smooth weight function")
    print("- Tukey: Complete rejection of large outliers, sharp cutoff")
    print("- Cauchy: Smooth continuous weighting, good for moderate outliers")
    print("- Standard: Sensitive to outliers, fastest but least robust")


if __name__ == "__main__":
    main()
