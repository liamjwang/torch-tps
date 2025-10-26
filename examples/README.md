# IRLS Examples and Demos

This directory contains comprehensive examples and demonstrations of the IRLS (Iterative Reweighted Least Squares) functionality in the Thin Plate Spline implementation.

## Overview

The IRLS implementation adds robust outlier rejection capabilities to the Thin Plate Spline, making it more resilient to noisy data and outliers. This is achieved through iterative reweighting using robust loss functions.

## Examples

### 1. `outlier_rejection_demo.py`
**Purpose**: Demonstrates basic outlier rejection capabilities

**Features**:
- Generates test data with known outliers
- Compares standard vs robust fitting methods
- Shows performance improvements with outliers
- Visualizes results with comprehensive plots
- Displays convergence information

**Usage**:
```bash
python examples/outlier_rejection_demo.py
```

### 2. `loss_function_comparison.py`
**Purpose**: Compares different robust loss functions

**Features**:
- Tests Huber, Tukey, and Cauchy loss functions
- Multiple outlier scenarios (few large, many small, extreme)
- Performance metrics and visualizations
- Loss function characteristics plots
- Detailed performance summaries

**Usage**:
```bash
python examples/loss_function_comparison.py
```

### 3. `performance_benchmark.py`
**Purpose**: Comprehensive performance benchmarking

**Features**:
- Benchmarks across different data sizes
- Tests outlier ratio impact
- Convergence behavior analysis
- GPU/CPU performance comparison
- Command-line interface with options

**Usage**:
```bash
# Basic benchmark
python examples/performance_benchmark.py

# GPU benchmark
python examples/performance_benchmark.py --device cuda

# Custom parameters
python examples/performance_benchmark.py --max-points 2000 --step 200
```

### 4. `interactive_irls_demo.py`
**Purpose**: Interactive visualization and experimentation

**Features**:
- Real-time parameter adjustment
- Interactive outlier addition/removal
- Live loss function switching
- Convergence monitoring
- Weight visualization

**Usage**:
```bash
python examples/interactive_irls_demo.py
```

### 5. `outlier_analysis_demo.py`
**Purpose**: Detailed outlier analysis and reporting

**Features**:
- Comprehensive outlier detection
- Statistical analysis of weights and residuals
- Detection accuracy metrics
- JSON export for further analysis
- Detailed outlier information

**Usage**:
```bash
python examples/outlier_analysis_demo.py
```

### 6. `new_api_demo.py`
**Purpose**: Demonstrates the new fit() API

**Features**:
- Shows new `fit(return_outlier_info=True)` API
- Demonstrates backward compatibility
- Compares old vs new usage patterns
- Visualizes results from new API

**Usage**:
```bash
python examples/new_api_demo.py
```

### 7. `ransac_demo.py`
**Purpose**: Demonstrates RANSAC robust fitting

**Features**:
- Compares RANSAC with IRLS methods
- Shows parameter sensitivity analysis
- Demonstrates iteration process
- Visualizes outlier detection performance

**Usage**:
```bash
python examples/ransac_demo.py
```

## Key Features Demonstrated

### Robust Loss Functions
- **Huber**: `w(r) = min(1, threshold/|r|)` - Good balance of robustness and efficiency
- **Tukey**: `w(r) = (1-(r/c)²)²` if |r|≤c, else 0 - Complete rejection of large outliers
- **Cauchy**: `w(r) = 1/(1+r²)` - Smooth continuous weighting
- **RANSAC**: Random sampling with consensus - Excellent for high outlier ratios

### Analysis Methods
- `get_outlier_analysis()`: Detailed outlier detection and statistics
- `get_fitting_summary()`: Comprehensive fitting process information
- `get_iteration_history()`: Convergence tracking
- `get_outlier_weights()`: Weight computation for any data

### Performance Characteristics
- **Convergence**: Typically 1-10 iterations
- **Scalability**: Linear with data size
- **GPU Support**: Full CUDA compatibility
- **Memory**: Efficient tensor operations

## Usage Patterns

### Basic Robust Fitting
```python
from torch_tps import ThinPlateSpline

# Enable robust fitting
tps = ThinPlateSpline(
    alpha=0.1,
    order=2,
    robust_fitting=True,
    loss_function="huber",
    max_iterations=30
)

# Standard fit (backward compatible)
tps.fit(X, Y)
Y_pred = tps.transform(X_test)

# New API: fit with outlier analysis
tps, analysis = tps.fit(X, Y, return_outlier_info=True)
print(f"Detected {analysis['outlier_count']} outliers")
```

### Outlier Analysis (New API)
```python
# New convenient API
tps, analysis = tps.fit(X, Y, return_outlier_info=True)

print(f"Detected {analysis['outlier_count']} outliers")
print(f"Outlier ratio: {analysis['outlier_ratio']:.2%}")

# Access detailed information
for outlier in analysis['outlier_info']:
    print(f"Outlier at index {outlier['index']}: "
          f"weight={outlier['mean_weight']:.3f}")
```

### RANSAC Usage
```python
# RANSAC robust fitting
tps = ThinPlateSpline(
    alpha=0.1,
    order=2,
    robust_fitting=True,
    loss_function="ransac",
    ransac_max_iterations=1000,
    ransac_threshold=1.0,
    ransac_min_samples=8
)

tps.fit(X, Y)
Y_pred = tps.transform(X_test)
```

### Fitting Summary
```python
# Get fitting process summary
summary = tps.get_fitting_summary()

print(f"Converged: {summary['converged']}")
print(f"Iterations: {summary['iterations']}")
print(f"Final parameter change: {summary['final_param_change']:.2e}")
```

## Requirements

All examples require:
- `torch` (PyTorch)
- `matplotlib` (for visualizations)
- `numpy` (for numerical operations)
- `torch_tps` (this package)

Optional:
- `pytest` (for running tests)
- CUDA-compatible GPU (for GPU benchmarks)

## Running Tests

Comprehensive unit tests are available:

```bash
# Run all IRLS tests
python -m pytest tests/test_irls.py -v

# Run specific test categories
python -m pytest tests/test_irls.py::TestIRLS -v
python -m pytest tests/test_irls.py::TestRobustLossFunctions -v
```

## Performance Tips

1. **Loss Function Selection**:
   - Use Huber for general-purpose robust fitting
   - Use Tukey for datasets with extreme outliers
   - Use Cauchy for smooth, continuous weighting

2. **Parameter Tuning**:
   - Start with default parameters (usually work well)
   - Adjust `huber_threshold` (1.345) for sensitivity
   - Adjust `tukey_c` (4.685) for outlier rejection strength

3. **Convergence**:
   - Most problems converge in 5-15 iterations
   - Increase `max_iterations` for difficult cases
   - Adjust `convergence_threshold` for precision

4. **Performance**:
   - Use GPU for large datasets (>1000 points)
   - Standard fitting is faster for clean data
   - Robust fitting adds ~2-5x overhead

## Troubleshooting

### Common Issues

1. **Slow Convergence**: Increase `max_iterations` or adjust `convergence_threshold`
2. **Too Many Outliers**: Lower `outlier_threshold` in analysis
3. **Poor Outlier Detection**: Try different loss functions or adjust parameters
4. **Memory Issues**: Use smaller batch sizes or CPU instead of GPU

### Debugging

Use the analysis methods to understand what's happening:

```python
# Check convergence
history = tps.get_iteration_history()
print(f"Converged in {len(history)} iterations")

# Check outlier detection
analysis = tps.get_outlier_analysis(X, Y)
print(f"Weight statistics: {analysis['weight_stats']}")
```

## Contributing

When adding new examples or demos:

1. Follow the existing code style
2. Add comprehensive docstrings
3. Include usage examples
4. Test with different data scenarios
5. Update this README

## License

Same as the main torch-tps package.
