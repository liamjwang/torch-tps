#!/usr/bin/env python3
"""
Interactive visualization demo for IRLS robust fitting.

This script creates an interactive visualization that allows users to:
1. Add/remove outliers interactively
2. Compare different loss functions in real-time
3. See the effect of different parameters
4. Visualize the robust weights assigned to each point
"""

import torch
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.widgets import Button, Slider, RadioButtons
from torch_tps import ThinPlateSpline


class InteractiveIRLSDemo:
    """Interactive demo for IRLS robust fitting"""
    
    def __init__(self):
        self.fig, self.axes = plt.subplots(2, 2, figsize=(15, 12))
        self.fig.suptitle('Interactive IRLS Robust Fitting Demo', fontsize=16)
        
        # Initialize data
        self.setup_data()
        
        # Initialize models
        self.models = {}
        self.current_loss = 'huber'
        self.current_alpha = 0.1
        self.current_huber_threshold = 1.345
        self.current_tukey_c = 4.685
        
        # Setup plots
        self.setup_plots()
        
        # Setup controls
        self.setup_controls()
        
        # Initial fit
        self.update_fit()
        
    def setup_data(self):
        """Setup initial data"""
        torch.manual_seed(42)
        n_points = 50
        
        # Generate clean data
        x = torch.linspace(-3, 3, n_points)
        y_true = torch.sin(x) + 0.1 * torch.randn(n_points)
        
        # Add some initial outliers
        y_data = y_true.clone()
        outlier_indices = [10, 20, 30, 40]
        y_data[outlier_indices] += 2.0
        
        self.X = x.unsqueeze(1)
        self.Y_true = y_true.unsqueeze(1)
        self.Y_data = y_data.unsqueeze(1)
        self.outlier_indices = set(outlier_indices)
        
        # Convert to numpy for plotting
        self.x_np = x.numpy()
        self.y_true_np = y_true.numpy()
        self.y_data_np = y_data.numpy()
        
    def setup_plots(self):
        """Setup the plotting areas"""
        # Plot 1: Data and fits
        self.ax_data = self.axes[0, 0]
        self.ax_data.set_title('Data and Fits')
        self.ax_data.set_xlabel('X')
        self.ax_data.set_ylabel('Y')
        self.ax_data.grid(True, alpha=0.3)
        
        # Plot 2: Residuals
        self.ax_residuals = self.axes[0, 1]
        self.ax_residuals.set_title('Residuals')
        self.ax_residuals.set_xlabel('X')
        self.ax_residuals.set_ylabel('Residual')
        self.ax_residuals.grid(True, alpha=0.3)
        
        # Plot 3: Weights
        self.ax_weights = self.axes[1, 0]
        self.ax_weights.set_title('Robust Weights')
        self.ax_weights.set_xlabel('X')
        self.ax_weights.set_ylabel('Weight')
        self.ax_weights.grid(True, alpha=0.3)
        
        # Plot 4: Convergence
        self.ax_convergence = self.axes[1, 1]
        self.ax_convergence.set_title('Convergence History')
        self.ax_convergence.set_xlabel('Iteration')
        self.ax_convergence.set_ylabel('Parameter Change')
        self.ax_convergence.grid(True, alpha=0.3)
        
    def setup_controls(self):
        """Setup interactive controls"""
        # Create control areas
        plt.subplots_adjust(bottom=0.25)
        
        # Loss function selection
        ax_loss = plt.axes([0.02, 0.15, 0.15, 0.05])
        self.loss_radio = RadioButtons(ax_loss, ('huber', 'tukey', 'cauchy'))
        self.loss_radio.on_clicked(self.update_loss_function)
        
        # Alpha slider
        ax_alpha = plt.axes([0.25, 0.15, 0.3, 0.03])
        self.alpha_slider = Slider(ax_alpha, 'Alpha', 0.0, 1.0, valinit=self.current_alpha)
        self.alpha_slider.on_changed(self.update_alpha)
        
        # Huber threshold slider
        ax_huber = plt.axes([0.6, 0.15, 0.3, 0.03])
        self.huber_slider = Slider(ax_huber, 'Huber Threshold', 0.5, 3.0, valinit=self.current_huber_threshold)
        self.huber_slider.on_changed(self.update_huber_threshold)
        
        # Tukey C slider
        ax_tukey = plt.axes([0.6, 0.1, 0.3, 0.03])
        self.tukey_slider = Slider(ax_tukey, 'Tukey C', 2.0, 8.0, valinit=self.current_tukey_c)
        self.tukey_slider.on_changed(self.update_tukey_c)
        
        # Reset button
        ax_reset = plt.axes([0.02, 0.05, 0.1, 0.04])
        self.reset_button = Button(ax_reset, 'Reset Data')
        self.reset_button.on_clicked(self.reset_data)
        
        # Add outlier button
        ax_add = plt.axes([0.15, 0.05, 0.1, 0.04])
        self.add_button = Button(ax_add, 'Add Outlier')
        self.add_button.on_clicked(self.add_outlier)
        
        # Remove outlier button
        ax_remove = plt.axes([0.28, 0.05, 0.1, 0.04])
        self.remove_button = Button(ax_remove, 'Remove Outlier')
        self.remove_button.on_clicked(self.remove_outlier)
        
    def update_loss_function(self, label):
        """Update loss function"""
        self.current_loss = label
        self.update_fit()
        
    def update_alpha(self, val):
        """Update alpha parameter"""
        self.current_alpha = val
        self.update_fit()
        
    def update_huber_threshold(self, val):
        """Update Huber threshold"""
        self.current_huber_threshold = val
        if self.current_loss == 'huber':
            self.update_fit()
            
    def update_tukey_c(self, val):
        """Update Tukey C parameter"""
        self.current_tukey_c = val
        if self.current_loss == 'tukey':
            self.update_fit()
            
    def reset_data(self, event):
        """Reset data to clean version"""
        self.Y_data = self.Y_true.clone()
        self.outlier_indices = set()
        self.y_data_np = self.Y_data[:, 0].numpy()
        self.update_fit()
        
    def add_outlier(self, event):
        """Add a random outlier"""
        available_indices = set(range(len(self.x_np))) - self.outlier_indices
        if available_indices:
            idx = np.random.choice(list(available_indices))
            self.outlier_indices.add(idx)
            self.Y_data[idx] += 2.0 * torch.randn(1, 1)
            self.y_data_np = self.Y_data[:, 0].numpy()
            self.update_fit()
            
    def remove_outlier(self, event):
        """Remove a random outlier"""
        if self.outlier_indices:
            idx = np.random.choice(list(self.outlier_indices))
            self.outlier_indices.remove(idx)
            # Reset to clean value
            self.Y_data[idx] = self.Y_true[idx].clone()
            self.y_data_np = self.Y_data[:, 0].numpy()
            self.update_fit()
            
    def get_model_config(self):
        """Get current model configuration"""
        config = {
            'alpha': self.current_alpha,
            'order': 2,
            'robust_fitting': True,
            'loss_function': self.current_loss,
            'max_iterations': 30
        }
        
        if self.current_loss == 'huber':
            config['huber_threshold'] = self.current_huber_threshold
        elif self.current_loss == 'tukey':
            config['tukey_c'] = self.current_tukey_c
            
        return config
        
    def update_fit(self):
        """Update the fit and plots"""
        # Clear all plots
        for ax in self.axes.flat:
            ax.clear()
        self.setup_plots()
        
        # Fit models
        config = self.get_model_config()
        
        # Standard model
        tps_standard = ThinPlateSpline(alpha=self.current_alpha, order=2, robust_fitting=False)
        tps_standard.fit(self.X, self.Y_data)
        Y_pred_standard = tps_standard.transform(self.X)
        
        # Robust model
        tps_robust = ThinPlateSpline(**config)
        tps_robust.fit(self.X, self.Y_data)
        Y_pred_robust = tps_robust.transform(self.X)
        
        # Get weights and history
        weights = tps_robust.get_outlier_weights(self.X, self.Y_data)
        history = tps_robust.get_iteration_history()
        
        # Convert to numpy
        y_pred_standard_np = Y_pred_standard[:, 0].numpy()
        y_pred_robust_np = Y_pred_robust[:, 0].numpy()
        weights_np = weights[:, 0].numpy()
        
        # Plot 1: Data and fits
        self.ax_data.plot(self.x_np, self.y_true_np, 'g-', label='True Function', linewidth=2)
        self.ax_data.scatter(self.x_np, self.y_data_np, c='blue', alpha=0.6, s=30, label='Data')
        
        # Highlight outliers
        outlier_x = [self.x_np[i] for i in self.outlier_indices]
        outlier_y = [self.y_data_np[i] for i in self.outlier_indices]
        self.ax_data.scatter(outlier_x, outlier_y, c='red', s=100, marker='x', label='Outliers')
        
        self.ax_data.plot(self.x_np, y_pred_standard_np, 'r--', label='Standard Fit', linewidth=2)
        self.ax_data.plot(self.x_np, y_pred_robust_np, 'b-', label=f'{self.current_loss.title()} Fit', linewidth=2)
        self.ax_data.legend()
        
        # Plot 2: Residuals
        residuals_standard = self.y_data_np - y_pred_standard_np
        residuals_robust = self.y_data_np - y_pred_robust_np
        
        self.ax_residuals.scatter(self.x_np, residuals_standard, c='red', alpha=0.6, s=30, label='Standard')
        self.ax_residuals.scatter(self.x_np, residuals_robust, c='blue', alpha=0.6, s=30, label=f'{self.current_loss.title()}')
        self.ax_residuals.axhline(y=0, color='black', linestyle='-', alpha=0.3)
        self.ax_residuals.legend()
        
        # Plot 3: Weights
        self.ax_weights.scatter(self.x_np, weights_np, c='blue', alpha=0.6, s=30)
        
        # Highlight outliers
        outlier_weights = [weights_np[i] for i in self.outlier_indices]
        self.ax_weights.scatter(outlier_x, outlier_weights, c='red', s=100, marker='x')
        
        self.ax_weights.set_ylim(0, 1.1)
        
        # Plot 4: Convergence
        if history:
            iterations = [h['iteration'] for h in history]
            param_changes = [h['parameter_change'] for h in history]
            self.ax_convergence.semilogy(iterations, param_changes, 'o-', linewidth=2, markersize=6)
            self.ax_convergence.set_title(f'Convergence ({len(history)} iterations)')
        
        # Update title with current parameters
        title = f'Loss: {self.current_loss.title()}, Alpha: {self.current_alpha:.2f}'
        if self.current_loss == 'huber':
            title += f', Threshold: {self.current_huber_threshold:.2f}'
        elif self.current_loss == 'tukey':
            title += f', C: {self.current_tukey_c:.2f}'
        
        self.fig.suptitle(f'Interactive IRLS Demo - {title}', fontsize=14)
        
        # Compute and display metrics
        mse_standard = np.mean((y_pred_standard_np - self.y_true_np)**2)
        mse_robust = np.mean((y_pred_robust_np - self.y_true_np)**2)
        
        # Add text box with metrics
        metrics_text = f'MSE Standard: {mse_standard:.4f}\nMSE Robust: {mse_robust:.4f}\nImprovement: {(mse_standard-mse_robust)/mse_standard*100:.1f}%'
        self.ax_data.text(0.02, 0.98, metrics_text, transform=self.ax_data.transAxes, 
                         verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
        
        plt.draw()
        
    def show(self):
        """Show the interactive demo"""
        plt.show()


def main():
    """Main function to run the interactive demo"""
    print("Starting Interactive IRLS Demo...")
    print("Controls:")
    print("- Use radio buttons to select loss function")
    print("- Adjust sliders to change parameters")
    print("- Click 'Add Outlier' to add random outliers")
    print("- Click 'Remove Outlier' to remove random outliers")
    print("- Click 'Reset Data' to return to clean data")
    print("\nClose the window to exit.")
    
    demo = InteractiveIRLSDemo()
    demo.show()


if __name__ == "__main__":
    main()
