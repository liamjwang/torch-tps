#!/usr/bin/env python3
"""
Performance benchmark script for IRLS-enabled Thin Plate Spline.

This script benchmarks the performance of standard vs robust fitting methods
across different data sizes, outlier proportions, and hardware configurations.
"""

import time
import torch
import numpy as np
import matplotlib.pyplot as plt
from torch_tps import ThinPlateSpline
import argparse


class PerformanceBenchmark:
    """Benchmark class for performance testing"""
    
    def __init__(self, device='cpu', verbose=True):
        self.device = torch.device(device)
        self.verbose = verbose
        
    def log(self, message):
        """Log message if verbose"""
        if self.verbose:
            print(message)
    
    def generate_benchmark_data(self, n_points, n_outliers, outlier_magnitude=2.0, noise_level=0.1):
        """Generate benchmark data with outliers"""
        torch.manual_seed(42)
        
        # Generate 2D data
        d = 2
        X = torch.randn(n_points, d, device=self.device)
        Y_true = torch.sin(X[:, 0:1]) + torch.cos(X[:, 1:2]) + noise_level * torch.randn(n_points, 1, device=self.device)
        
        # Add outliers
        Y_outliers = Y_true.clone()
        if n_outliers > 0:
            outlier_indices = torch.randperm(n_points, device=self.device)[:n_outliers]
            Y_outliers[outlier_indices] += outlier_magnitude * torch.randn(n_outliers, 1, device=self.device)
        
        return X, Y_true, Y_outliers
    
    def benchmark_fitting_time(self, X, Y, method_config, n_runs=5):
        """Benchmark fitting time for a given method"""
        times = []
        
        for _ in range(n_runs):
            tps = ThinPlateSpline(alpha=0.1, order=2, device=self.device, **method_config)
            
            start_time = time.time()
            tps.fit(X, Y)
            end_time = time.time()
            
            times.append(end_time - start_time)
        
        return {
            'mean_time': np.mean(times),
            'std_time': np.std(times),
            'min_time': np.min(times),
            'max_time': np.max(times),
            'times': times
        }
    
    def benchmark_transform_time(self, tps, X_test, n_runs=10):
        """Benchmark transform time"""
        times = []
        
        for _ in range(n_runs):
            start_time = time.time()
            _ = tps.transform(X_test)
            end_time = time.time()
            
            times.append(end_time - start_time)
        
        return {
            'mean_time': np.mean(times),
            'std_time': np.std(times),
            'min_time': np.min(times),
            'max_time': np.max(times),
            'times': times
        }
    
    def run_size_benchmark(self, max_points=1000, step=100):
        """Benchmark performance vs data size"""
        self.log("Running size benchmark...")
        
        sizes = list(range(step, max_points + 1, step))
        methods = {
            'Standard': {'robust_fitting': False},
            'Huber': {'robust_fitting': True, 'loss_function': 'huber', 'max_iterations': 20},
            'Tukey': {'robust_fitting': True, 'loss_function': 'tukey', 'max_iterations': 20},
            'Cauchy': {'robust_fitting': True, 'loss_function': 'cauchy', 'max_iterations': 20}
        }
        
        results = {method: {'sizes': [], 'fit_times': [], 'transform_times': []} for method in methods}
        
        for size in sizes:
            self.log(f"  Testing size: {size}")
            
            # Generate data
            X, Y_true, Y_outliers = self.generate_benchmark_data(size, size // 10)
            X_test = torch.randn(size, 2, device=self.device)
            
            for method_name, config in methods.items():
                # Benchmark fitting
                fit_results = self.benchmark_fitting_time(X, Y_outliers, config, n_runs=3)
                
                # Benchmark transform
                tps = ThinPlateSpline(alpha=0.1, order=2, device=self.device, **config)
                tps.fit(X, Y_outliers)
                transform_results = self.benchmark_transform_time(tps, X_test, n_runs=5)
                
                results[method_name]['sizes'].append(size)
                results[method_name]['fit_times'].append(fit_results['mean_time'])
                results[method_name]['transform_times'].append(transform_results['mean_time'])
        
        return results
    
    def run_outlier_benchmark(self, n_points=200, max_outlier_ratio=0.5):
        """Benchmark performance vs outlier ratio"""
        self.log("Running outlier ratio benchmark...")
        
        outlier_ratios = np.linspace(0.0, max_outlier_ratio, 11)
        methods = {
            'Standard': {'robust_fitting': False},
            'Huber': {'robust_fitting': True, 'loss_function': 'huber', 'max_iterations': 20},
            'Tukey': {'robust_fitting': True, 'loss_function': 'tukey', 'max_iterations': 20},
            'Cauchy': {'robust_fitting': True, 'loss_function': 'cauchy', 'max_iterations': 20}
        }
        
        results = {method: {'ratios': [], 'fit_times': [], 'mse_values': []} for method in methods}
        
        for ratio in outlier_ratios:
            n_outliers = int(n_points * ratio)
            self.log(f"  Testing outlier ratio: {ratio:.2f} ({n_outliers} outliers)")
            
            # Generate data
            X, Y_true, Y_outliers = self.generate_benchmark_data(n_points, n_outliers)
            
            for method_name, config in methods.items():
                # Benchmark fitting
                fit_results = self.benchmark_fitting_time(X, Y_outliers, config, n_runs=3)
                
                # Compute MSE
                tps = ThinPlateSpline(alpha=0.1, order=2, device=self.device, **config)
                tps.fit(X, Y_outliers)
                Y_pred = tps.transform(X)
                mse = torch.mean((Y_pred - Y_true)**2).item()
                
                results[method_name]['ratios'].append(ratio)
                results[method_name]['fit_times'].append(fit_results['mean_time'])
                results[method_name]['mse_values'].append(mse)
        
        return results
    
    def run_convergence_benchmark(self, n_points=200, n_outliers=40):
        """Benchmark convergence behavior"""
        self.log("Running convergence benchmark...")
        
        methods = {
            'Huber': {'robust_fitting': True, 'loss_function': 'huber'},
            'Tukey': {'robust_fitting': True, 'loss_function': 'tukey'},
            'Cauchy': {'robust_fitting': True, 'loss_function': 'cauchy'}
        }
        
        results = {}
        
        # Generate data
        X, Y_true, Y_outliers = self.generate_benchmark_data(n_points, n_outliers)
        
        for method_name, config in methods.items():
            self.log(f"  Testing {method_name} convergence...")
            
            tps = ThinPlateSpline(alpha=0.1, order=2, device=self.device, **config)
            tps.fit(X, Y_outliers)
            
            history = tps.get_iteration_history()
            
            results[method_name] = {
                'iterations': len(history),
                'final_param_change': history[-1]['parameter_change'] if history else 0,
                'final_max_residual': history[-1]['max_residual'] if history else 0,
                'final_mean_weight': history[-1]['mean_weight'] if history else 1,
                'history': history
            }
        
        return results
    
    def plot_size_benchmark(self, results):
        """Plot size benchmark results"""
        fig, axes = plt.subplots(1, 2, figsize=(15, 6))
        
        colors = {'Standard': 'red', 'Huber': 'blue', 'Tukey': 'green', 'Cauchy': 'orange'}
        
        # Plot fitting times
        for method, data in results.items():
            axes[0].plot(data['sizes'], data['fit_times'], 'o-', 
                         label=method, color=colors[method], linewidth=2, markersize=6)
        
        axes[0].set_xlabel('Number of Points')
        axes[0].set_ylabel('Fitting Time (seconds)')
        axes[0].set_title('Fitting Time vs Data Size')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        axes[0].set_yscale('log')
        
        # Plot transform times
        for method, data in results.items():
            axes[1].plot(data['sizes'], data['transform_times'], 's-', 
                         label=method, color=colors[method], linewidth=2, markersize=6)
        
        axes[1].set_xlabel('Number of Points')
        axes[1].set_ylabel('Transform Time (seconds)')
        axes[1].set_title('Transform Time vs Data Size')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)
        axes[1].set_yscale('log')
        
        plt.tight_layout()
        plt.show()
    
    def plot_outlier_benchmark(self, results):
        """Plot outlier benchmark results"""
        fig, axes = plt.subplots(1, 2, figsize=(15, 6))
        
        colors = {'Standard': 'red', 'Huber': 'blue', 'Tukey': 'green', 'Cauchy': 'orange'}
        
        # Plot fitting times
        for method, data in results.items():
            axes[0].plot(data['ratios'], data['fit_times'], 'o-', 
                         label=method, color=colors[method], linewidth=2, markersize=6)
        
        axes[0].set_xlabel('Outlier Ratio')
        axes[0].set_ylabel('Fitting Time (seconds)')
        axes[0].set_title('Fitting Time vs Outlier Ratio')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        
        # Plot MSE values
        for method, data in results.items():
            axes[1].plot(data['ratios'], data['mse_values'], 's-', 
                         label=method, color=colors[method], linewidth=2, markersize=6)
        
        axes[1].set_xlabel('Outlier Ratio')
        axes[1].set_ylabel('MSE')
        axes[1].set_title('MSE vs Outlier Ratio')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)
        axes[1].set_yscale('log')
        
        plt.tight_layout()
        plt.show()
    
    def plot_convergence_benchmark(self, results):
        """Plot convergence benchmark results"""
        fig, axes = plt.subplots(1, 2, figsize=(15, 6))
        
        colors = {'Huber': 'blue', 'Tukey': 'green', 'Cauchy': 'orange'}
        
        # Plot parameter change convergence
        for method, data in results.items():
            if data['history']:
                iterations = [h['iteration'] for h in data['history']]
                param_changes = [h['parameter_change'] for h in data['history']]
                axes[0].semilogy(iterations, param_changes, 'o-', 
                                label=method, color=colors[method], linewidth=2, markersize=6)
        
        axes[0].set_xlabel('Iteration')
        axes[0].set_ylabel('Parameter Change')
        axes[0].set_title('Convergence History')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        
        # Plot mean weight evolution
        for method, data in results.items():
            if data['history']:
                iterations = [h['iteration'] for h in data['history']]
                mean_weights = [h['mean_weight'] for h in data['history']]
                axes[1].plot(iterations, mean_weights, 's-', 
                           label=method, color=colors[method], linewidth=2, markersize=6)
        
        axes[1].set_xlabel('Iteration')
        axes[1].set_ylabel('Mean Weight')
        axes[1].set_title('Mean Weight Evolution')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
    
    def print_summary(self, size_results, outlier_results, convergence_results):
        """Print benchmark summary"""
        print("\n" + "="*60)
        print("PERFORMANCE BENCHMARK SUMMARY")
        print("="*60)
        
        print(f"\nDevice: {self.device}")
        print(f"PyTorch version: {torch.__version__}")
        
        # Size benchmark summary
        print(f"\nSize Benchmark (up to {max(size_results['Standard']['sizes'])} points):")
        print(f"{'Method':<10} {'Avg Fit Time':<15} {'Avg Transform Time':<20}")
        print("-" * 50)
        for method in ['Standard', 'Huber', 'Tukey', 'Cauchy']:
            avg_fit = np.mean(size_results[method]['fit_times'])
            avg_transform = np.mean(size_results[method]['transform_times'])
            print(f"{method:<10} {avg_fit:<15.4f} {avg_transform:<20.6f}")
        
        # Outlier benchmark summary
        print(f"\nOutlier Benchmark (up to 50% outliers):")
        print(f"{'Method':<10} {'Avg Fit Time':<15} {'Final MSE':<15}")
        print("-" * 45)
        for method in ['Standard', 'Huber', 'Tukey', 'Cauchy']:
            avg_fit = np.mean(outlier_results[method]['fit_times'])
            final_mse = outlier_results[method]['mse_values'][-1]
            print(f"{method:<10} {avg_fit:<15.4f} {final_mse:<15.6f}")
        
        # Convergence summary
        print(f"\nConvergence Summary:")
        print(f"{'Method':<10} {'Avg Iterations':<15} {'Final Param Change':<20}")
        print("-" * 50)
        for method in ['Huber', 'Tukey', 'Cauchy']:
            avg_iterations = convergence_results[method]['iterations']
            final_change = convergence_results[method]['final_param_change']
            print(f"{method:<10} {avg_iterations:<15} {final_change:<20.2e}")


def main():
    """Main benchmark function"""
    parser = argparse.ArgumentParser(description='IRLS Performance Benchmark')
    parser.add_argument('--device', default='cpu', choices=['cpu', 'cuda'], 
                       help='Device to run benchmark on')
    parser.add_argument('--max-points', type=int, default=1000,
                       help='Maximum number of points for size benchmark')
    parser.add_argument('--step', type=int, default=100,
                       help='Step size for size benchmark')
    parser.add_argument('--no-plots', action='store_true',
                       help='Skip generating plots')
    
    args = parser.parse_args()
    
    # Check CUDA availability
    if args.device == 'cuda' and not torch.cuda.is_available():
        print("CUDA not available, falling back to CPU")
        args.device = 'cpu'
    
    print("IRLS Performance Benchmark")
    print("=" * 50)
    
    # Initialize benchmark
    benchmark = PerformanceBenchmark(device=args.device)
    
    # Run benchmarks
    print("Running benchmarks...")
    
    # Size benchmark
    size_results = benchmark.run_size_benchmark(max_points=args.max_points, step=args.step)
    
    # Outlier benchmark
    outlier_results = benchmark.run_outlier_benchmark()
    
    # Convergence benchmark
    convergence_results = benchmark.run_convergence_benchmark()
    
    # Print summary
    benchmark.print_summary(size_results, outlier_results, convergence_results)
    
    # Generate plots
    if not args.no_plots:
        print("\nGenerating plots...")
        benchmark.plot_size_benchmark(size_results)
        benchmark.plot_outlier_benchmark(outlier_results)
        benchmark.plot_convergence_benchmark(convergence_results)
    
    print("\nBenchmark completed!")


if __name__ == "__main__":
    main()
