from __future__ import annotations

import torch
import torch.linalg

from .polynomial_transform import PolynomialFeatures


class ThinPlateSpline:
    """Solve the Thin Plate Spline interpolation.

    In fact, this class supports the more general multi-dimensional polyharmonic spline interpolation.

    It learns a non-linear elastic mapping function f: R^d -> R given n control points (x_i, y_i)_i
    where x_i \\in R^d and y_i \\in R.

    The problem is formally stated as:
    f = min_f E_{fit}(f) + \\alpha E_{reg}(f)      (1)

    where E_{fit}(f) = \\sum_{i=1}^n (y_i - f(x_i))^2  (Least square objectif)
    and E_{reg}(f) = \\int \\|\\nabla^{order} f \\|_2^2 dx (Regularization)
    which penalizes the norm of the order-th derivatives of the learnt function.

    When the regularization alpha is 0, then this becomes equivalent to minimizing E_{reg}
    under the constraints f(x_i) = y_i.

    NOTE: In the classical 2 dimensionnal TPS, the spline order is 2.

    Using Euler-Lagrange, one can show that the function solutions are of the form:
    f(x) = P(x) + \\sum_i w_i G(\\|x - x_i\\|_2), with P a polynom of degree = order - 1
    and G are radial basis functions (RBF).

    It can be shown that the RBF follows:

    G(r) = r**(2 * order - d) log(r) for even dimension d
    or
    G(r) = r**(2 * order - d) for odd dimension d

    For TPS, this sets G(r) = r**2 log(r)
    As RBF, are not always defined in r = 0 (if 2 * order \\le d), we decided to use the common
    (but incorrect) TPS kernel instead of the mathematical one.

    Fitting the spline, amounts at finding the polynoms coefficients and the weights (w_i).

    Vectorized solution:
    --------------------

    Let X = (x_i) \\in R^{n x d} and Y = (y_i) \\in R^{n x v} be the control points and associated values.
    And X' = (x'_i) \\in R^{n' x d} be any set of points where we want to interpolate f.

    Note that we now have several values to interpolate for each position, which simply amounts at finding
    a mapping f_j for each value and concatenating them.

    X and X' can expended as its polynomial features X_p \\in R^{n x d_p} and X'_p \\in R^{n' x d_p}.
    For instance, TPS, the polynom is of degree one and the polynomial extension is simply the homogenous
    coordinates: X_p = (1, X). See PolynomialFeatures for more information.

    Let's call K(X') \\in R^{n' x n} the matrix of RBF values for any X'. K(X') = G(cdist(X', X)): it is the
    RBF applied to the radial distances to the control points.

    The polynoms coefficients can be vectorized into a matrix C \\in R^{d_p x v} (one polynom for each value)
    and finally we can also vectorize the RBF weights into W \\in R^{n x v} (One weight for each control point
    and each value).

    The function f can now be vectorized as:
    f(X') = X'_p C + K(X') W

    Learning the parameters C and W is done by solving the following system with the control points X:
            A      .   P   =   B
                          <=>
    |  K(X) , X_p |  | W |   |Y |
    |             |  |   | = |  |       (2)
    | X_p^T ,  0  |  | C |   |0 |

    The first row enforces f(X) = Y and the second adds orthogonality constraints.
    The system can be relaxed when \\alpha != 0, then one can show that same system can be solved
    by simply replacing K(X) by K(X) + alpha I.
    
    Per-axis regularization:
    ------------------------
    When alpha is provided as a per-axis vector, the regularization is weighted by the variance
    of each axis in the training data. This approximates per-axis regularization for the 
    isotropic RBF by giving more weight to axes with higher variance.

    To transform X', one can simply apply the learned parameters P = (W, C) with
    Y' = f(X') = X'_p C + K(X') W

    In our notations, we have:
    A \\in R^{(n + d_p) x (n + d_p)}
    P \\in R^{(n + d_p) x v}
    Y \\in R^{(n + d_p) x v}

    Attrs:
        alpha (float or torch.Tensor): Regularization parameter
            - If float: Applied uniformly to all dimensions
            - If torch.Tensor of shape (d,): Per-axis regularization values
            - If torch.Tensor of shape (1,): Broadcast to all dimensions
            Default: 0.0 (The mapping will enforce f(X) = Y)
        order (int): Order of the spline (minimizes the squared norm of the order-th derivatives)
            Default: 2 (Suited for TPS interpolation)
        enforce_tps_kernel (bool): Always use the RBF G(r) = r**2 log(r).
            This should be sub-optimal, but it yields good results in practice.
            Default: False
        device (torch.device): Torch device to run on (cuda for nvidia gpu)
            Default: cpu
        robust_fitting (bool): Enable robust fitting using Iterative Reweighted Least Squares (IRLS)
            or RANSAC for outlier-resistant spline fitting. Default: False
        loss_function (str): Robust fitting method. Options: "huber", "tukey", "cauchy", "ransac"
            Default: "huber"
        max_iterations (int): Maximum number of IRLS iterations. Default: 50
        convergence_threshold (float): Convergence threshold for IRLS parameter changes. Default: 1e-6
        huber_threshold (float): Threshold parameter for Huber loss function. Default: 1.345
        tukey_c (float): Scale parameter for Tukey loss function. Default: 4.685
        ransac_max_iterations (int): Maximum number of RANSAC iterations. Default: 1000
        ransac_min_samples (int): Minimum number of samples for RANSAC. If None, auto-calculated. Default: None
        ransac_threshold (float): Residual threshold for RANSAC inlier classification. Default: 1.0
        ransac_stop_probability (float): Probability threshold for RANSAC early stopping. Default: 0.99
        parameters (torch.Tensor): All the parameters P = (W, C). Shape: (n + d_p, v)
        control_points (torch.Tensor): Control points fitted (the last X given to fit). Shape: (n, d)
        _iteration_history (list): History of IRLS iterations (only populated when robust_fitting=True)
    """

    eps = 0  # Relaxed orthogonality constraints by setting it to 1e-6 ?

    def __init__(self, alpha=0.0, order=2, enforce_tps_kernel=False, device="cpu", 
                 robust_fitting=False, loss_function="huber", max_iterations=50, 
                 convergence_threshold=1e-6, huber_threshold=1.345, tukey_c=4.685,
                 ransac_max_iterations=1000, ransac_min_samples=None, ransac_threshold=1.0,
                 ransac_stop_probability=0.99) -> None:
        self._fitted = False
        self._polynomial_features = PolynomialFeatures(order - 1)

        self.alpha = alpha
        self.order = order
        self.enforce_tps_kernel = enforce_tps_kernel
        self.device = torch.device(device)
        
        # IRLS parameters
        self.robust_fitting = robust_fitting
        self.loss_function = loss_function
        self.max_iterations = max_iterations
        self.convergence_threshold = convergence_threshold
        self.huber_threshold = huber_threshold
        self.tukey_c = tukey_c
        
        # RANSAC parameters
        self.ransac_max_iterations = ransac_max_iterations
        self.ransac_min_samples = ransac_min_samples
        self.ransac_threshold = ransac_threshold
        self.ransac_stop_probability = ransac_stop_probability

        self.parameters = torch.tensor([], dtype=torch.float32)
        self.control_points = torch.tensor([], dtype=torch.float32)
        self._alpha_per_axis = None  # Will be set during fit
        self._alpha_scaling = None  # Scaling factors for per-axis regularization
        self._iteration_history = []  # Store iteration info for debugging
        self._ransac_history = []  # Store RANSAC iteration info

    def fit_temporal(self, X: torch.Tensor, Y: torch.Tensor, temporal_beta: float = 1.0) -> ThinPlateSpline:
        """Learn non-linear elastic mapping with temporal smoothness regularization
        
        Fits TPS to temporal sequence of data with additional penalty on parameter changes
        between consecutive frames. This enforces temporal coherence in the deformations.
        
        Args:
            X (torch.Tensor): Control points for each frame
                Shape: (T, n, d) where T is number of frames
            Y (torch.Tensor): Values for these control points at each frame
                Shape: (T, n, v)
            temporal_beta (float): Temporal regularization strength
                Higher values enforce more smoothness between frames
                
        Returns:
            ThinPlateSpline: self with parameters shape (T, n+d_p, v)
        """
        X = X.to(self.device)
        Y = Y.to(self.device)
        
        T, n, d = X.shape
        v = Y.shape[2]
        
        # Store control points (use first frame as reference)
        self.control_points = X[0]
        
        # Validate and process alpha parameter
        self._alpha_per_axis = self._process_alpha_parameter(self.alpha, d)
        
        # Compute scaling factors
        if torch.all(self._alpha_per_axis == self._alpha_per_axis[0]):
            self._alpha_scaling = None
        else:
            self._alpha_scaling = 1.0 / torch.sqrt(self._alpha_per_axis + 1e-8)
        
        # Polynomial features
        self._polynomial_features.fit(X[0])
        d_p = self._polynomial_features.transform(X[0]).shape[1]
        
        # Build coupled system for all frames
        # For each frame t: A_t P_t = B_t
        # Plus temporal coupling: β * ||P_t - P_{t-1}||²
        
        block_size = n + d_p
        total_size = T * block_size
        
        # Initialize large coupled system
        A_coupled = torch.zeros((total_size, total_size), dtype=torch.float32, device=self.device)
        B_coupled = torch.zeros((total_size, v), dtype=torch.float32, device=self.device)
        
        eps_reg = max(self.eps, 1e-8)
        
        for t in range(T):
            # Compute per-frame system matrices
            phi_t = self._radial_distance(X[t])  # (n, n)
            X_p_t = self._polynomial_features.transform(X[t])  # (n, d_p)
            alpha_reg_t = self._compute_per_axis_regularization(X[t])
            
            # Standard TPS system for frame t
            A_t = torch.vstack([
                torch.hstack([phi_t + alpha_reg_t + eps_reg * torch.eye(n, dtype=torch.float32, device=self.device), X_p_t]),
                torch.hstack([X_p_t.T, eps_reg * torch.eye(d_p, dtype=torch.float32, device=self.device)])
            ])
            
            B_t = torch.vstack([Y[t], torch.zeros((d_p, v), dtype=torch.float32, device=self.device)])
            
            # Place in coupled system
            start_idx = t * block_size
            end_idx = (t + 1) * block_size
            A_coupled[start_idx:end_idx, start_idx:end_idx] = A_t
            B_coupled[start_idx:end_idx] = B_t
            
            # Add temporal coupling to adjacent frames
            if t > 0:
                # Penalize ||P_t - P_{t-1}||²
                # This adds temporal_beta * I to both diagonal blocks and -temporal_beta * I to off-diagonals
                prev_start = (t - 1) * block_size
                prev_end = t * block_size
                
                # Add to current frame's block
                A_coupled[start_idx:end_idx, start_idx:end_idx] += temporal_beta * torch.eye(block_size, dtype=torch.float32, device=self.device)
                # Add to previous frame's block
                A_coupled[prev_start:prev_end, prev_start:prev_end] += temporal_beta * torch.eye(block_size, dtype=torch.float32, device=self.device)
                # Coupling terms
                A_coupled[start_idx:end_idx, prev_start:prev_end] -= temporal_beta * torch.eye(block_size, dtype=torch.float32, device=self.device)
                A_coupled[prev_start:prev_end, start_idx:end_idx] -= temporal_beta * torch.eye(block_size, dtype=torch.float32, device=self.device)
        
        # Solve coupled system
        P_coupled = torch.linalg.solve(A_coupled, B_coupled)
        
        # Reshape to (T, block_size, v)
        self.parameters = P_coupled.reshape(T, block_size, v)
        self._fitted = True
        
        return self

    def fit(self, X: torch.Tensor, Y: torch.Tensor, return_outlier_info: bool = False, 
            trajectory_smoothness: float = 0.0, Y_temporal: torch.Tensor = None, 
            current_frame: int = None) -> ThinPlateSpline | tuple[ThinPlateSpline, dict]:
        """Learn the non-linear elastic mapping f that matches Y given X

        It solves equation (2) to find the spline parameters. If robust_fitting=True,
        uses Iterative Reweighted Least Squares (IRLS) or RANSAC for outlier-resistant fitting.

        Args:
            X (torch.Tensor): Control points
                Shape: (n, d)
            Y (torch.Tensor): Values for these controls points
                Shape: (n, v)
            return_outlier_info (bool): If True, returns tuple of (self, outlier_info).
                If False, returns just self. Default: False
            trajectory_smoothness (float): Temporal smoothness penalty for trajectories.
                If > 0, requires Y_temporal and current_frame. Default: 0.0
            Y_temporal (torch.Tensor): Temporal sequence of Y values for all frames.
                Shape: (T, n, v). Required if trajectory_smoothness > 0. Default: None
            current_frame (int): Index of current frame in Y_temporal.
                Required if trajectory_smoothness > 0. Default: None

        Returns:
            ThinPlateSpline | tuple[ThinPlateSpline, dict]: 
                - If return_outlier_info=False: self
                - If return_outlier_info=True: (self, outlier_info_dict)
        """
        X = X.to(self.device)
        Y = Y.to(self.device)
        X = _ensure_2d(X)
        Y = _ensure_2d(Y)
        assert X.shape[0] == Y.shape[0]

        n, d = X.shape  # (n, d)
        self.control_points = X

        # Validate and process alpha parameter
        self._alpha_per_axis = self._process_alpha_parameter(self.alpha, d)

        # Compute scaling factors for per-axis regularization
        # For per-axis regularization, we scale coordinates inversely by sqrt(alpha)
        # Higher alpha = more regularization = less influence from that axis
        if torch.all(self._alpha_per_axis == self._alpha_per_axis[0]):
            # Uniform alpha - no scaling needed
            self._alpha_scaling = None
        else:
            # Per-axis alpha - compute scaling factors (1/sqrt(alpha))
            # Add small epsilon to avoid division by zero
            self._alpha_scaling = 1.0 / torch.sqrt(self._alpha_per_axis + 1e-8)
        
        # Compute radial distances (with per-axis scaling if applicable)
        phi = self._radial_distance(X)  # (n, n) (phi = K(X))

        # Polynomial expansion
        X_p = self._polynomial_features.fit(X).transform(X)  # (n, d_p)

        # Compute per-axis regularization weights
        alpha_reg = self._compute_per_axis_regularization(X)
        
        # Add trajectory smoothness regularization if requested
        if trajectory_smoothness > 0 and Y_temporal is not None and current_frame is not None:
            Y_temporal = Y_temporal.to(self.device)
            T = Y_temporal.shape[0]
            v = Y.shape[1]
            
            # Compute trajectory acceleration penalty: ||Y(t+1) - 2*Y(t) + Y(t-1)||²
            # Add this as a soft constraint to the fitting objective
            trajectory_penalty = torch.zeros((n, v), dtype=torch.float32, device=self.device)
            
            if 0 < current_frame < T - 1:
                # Central difference for acceleration
                Y_prev = Y_temporal[current_frame - 1]
                Y_curr = Y
                Y_next = Y_temporal[current_frame + 1]
                trajectory_accel = Y_next - 2 * Y_curr + Y_prev
                
                # Add penalty to target values (pull towards smooth trajectory)
                # This effectively modifies the fitting objective
                Y = Y - (trajectory_smoothness / (1 + trajectory_smoothness)) * trajectory_accel
            elif current_frame == 0 and T > 1:
                # Forward difference at start
                Y_curr = Y
                Y_next = Y_temporal[current_frame + 1]
                trajectory_diff = Y_next - Y_curr
                Y = Y - (trajectory_smoothness / (2 + trajectory_smoothness)) * trajectory_diff
            elif current_frame == T - 1 and T > 1:
                # Backward difference at end
                Y_prev = Y_temporal[current_frame - 1]
                Y_curr = Y
                trajectory_diff = Y_curr - Y_prev
                Y = Y - (trajectory_smoothness / (2 + trajectory_smoothness)) * trajectory_diff

        if self.robust_fitting:
            if self.loss_function == "ransac":
                self.parameters, self._ransac_history = self._fit_ransac(
                    phi, X_p, alpha_reg, Y, X
                )
            else:
                self.parameters, self._iteration_history = self._fit_robust(
                    phi, X_p, alpha_reg, Y
                )
        else:
            self.parameters = self._fit_standard(phi, X_p, alpha_reg, Y)
            
        self._fitted = True
        
        if return_outlier_info:
            outlier_info = self._compute_outlier_info(X, Y)
            return self, outlier_info
        else:
            return self

    def _fit_standard(self, phi: torch.Tensor, X_p: torch.Tensor, 
                     alpha_reg: torch.Tensor, Y: torch.Tensor) -> torch.Tensor:
        """Standard least squares fitting (original method)"""
        n = phi.shape[0]
        d_p = X_p.shape[1]
        
        # Add small regularization to prevent singularity
        eps_reg = max(self.eps, 1e-8)
        
        # Assemble system A P = B
        # A = |K + alpha_reg + eps_reg*I, X_p|
        #     |     X_p.T ,  eps_reg*I |
        A = torch.vstack(  # ((n + d_p), (n + d_p))
            [
                torch.hstack(  # (n, (n + d_p))
                    [phi + alpha_reg + eps_reg * torch.eye(n, dtype=X_p.dtype, device=self.device), X_p]
                ),
                torch.hstack(  # (d_p, (n + d_p))
                    [X_p.T, eps_reg * torch.eye(d_p, dtype=X_p.dtype, device=self.device)]
                ),
            ]
        )

        # B = | Y |
        #     | 0 |
        B = torch.vstack(  # ((n + d_p), v)
            [Y, torch.zeros((d_p, Y.shape[1]), dtype=X_p.dtype, device=self.device)]
        )

        return torch.linalg.solve(A, B)  # pylint: disable=not-callable

    def _fit_robust(self, phi: torch.Tensor, X_p: torch.Tensor, 
                   alpha_reg: torch.Tensor, Y: torch.Tensor) -> tuple[torch.Tensor, list]:
        """Robust fitting using Iterative Reweighted Least Squares (IRLS)"""
        n, d_p = X_p.shape
        v = Y.shape[1]
        
        # Initialize with standard least squares
        parameters = self._fit_standard(phi, X_p, alpha_reg, Y)
        iteration_history = []
        
        for iteration in range(self.max_iterations):
            # Compute residuals
            Y_pred = self._predict_from_parameters(phi, X_p, parameters)
            residuals = Y - Y_pred  # (n, v)
            
            # Compute robust weights
            weights = self._compute_robust_weights(residuals)  # (n, v)
            
            # Compute weighted system: W A P = W B
            # where W is diagonal with weights for each data point
            W_sqrt = torch.sqrt(weights)  # (n, v)
            
            # Weight the data points
            Y_weighted = W_sqrt * Y  # (n, v)
            
            # Weight the radial basis function matrix
            # Use mean weight across output dimensions for each data point
            mean_weights_sqrt = W_sqrt.mean(dim=1, keepdim=True)  # (n, 1)
            phi_weighted = phi * mean_weights_sqrt  # (n, n)
            
            # Weight the polynomial features
            X_p_weighted = X_p * mean_weights_sqrt  # (n, d_p)
            
            # Assemble weighted system with additional regularization to prevent singularity
            eps_reg = max(self.eps, 1e-8)  # Ensure minimum regularization
            A_weighted = torch.vstack(
                [
                    torch.hstack([phi_weighted + alpha_reg + eps_reg * torch.eye(n, dtype=X_p.dtype, device=self.device), X_p_weighted]),
                    torch.hstack([X_p.T, eps_reg * torch.eye(d_p, dtype=X_p.dtype, device=self.device)])
                ]
            )
            
            B_weighted = torch.vstack(
                [Y_weighted, torch.zeros((d_p, v), dtype=X_p.dtype, device=self.device)]
            )
            
            # Solve weighted system
            parameters_new = torch.linalg.solve(A_weighted, B_weighted)
            
            # Check convergence
            param_change = torch.norm(parameters_new - parameters) / (torch.norm(parameters) + 1e-8)
            
            iteration_info = {
                'iteration': iteration + 1,
                'parameter_change': param_change.item(),
                'max_residual': torch.max(torch.abs(residuals)).item(),
                'mean_weight': torch.mean(weights).item()
            }
            iteration_history.append(iteration_info)
            
            if param_change < self.convergence_threshold:
                break
                
            parameters = parameters_new
        
        return parameters, iteration_history

    def _fit_ransac(self, phi: torch.Tensor, X_p: torch.Tensor, 
                   alpha_reg: torch.Tensor, Y: torch.Tensor, X: torch.Tensor) -> tuple[torch.Tensor, list]:
        """Robust fitting using RANSAC (Random Sample Consensus)"""
        n, d_p = X_p.shape
        v = Y.shape[1]
        
        # Determine minimum sample size
        if self.ransac_min_samples is None:
            # For TPS, we need at least d_p + 1 points (polynomial degree + 1)
            min_samples = max(d_p + 1, 4)  # At least 4 points
        else:
            min_samples = self.ransac_min_samples
        
        min_samples = min(min_samples, n)  # Can't exceed total points
        
        best_parameters = None
        best_inlier_count = 0
        best_inlier_mask = None
        ransac_history = []
        
        # Calculate theoretical maximum iterations
        max_iterations = self.ransac_max_iterations
        
        for iteration in range(max_iterations):
            # Randomly sample minimum number of points
            sample_indices = torch.randperm(n, device=self.device)[:min_samples]
            
            # Extract sample
            phi_sample = phi[sample_indices][:, sample_indices]
            X_p_sample = X_p[sample_indices]
            Y_sample = Y[sample_indices]
            alpha_reg_sample = alpha_reg[sample_indices][:, sample_indices]
            
            try:
                # Fit model on sample
                parameters_sample = self._fit_standard(phi_sample, X_p_sample, alpha_reg_sample, Y_sample)
                
                # Evaluate model on all points
                # Need to create a model with the sample parameters to predict on all points
                temp_tps = ThinPlateSpline(alpha=self.alpha, order=self.order, device=self.device)
                temp_tps.parameters = parameters_sample
                temp_tps.control_points = X[sample_indices]  # Use sample control points
                temp_tps._polynomial_features = self._polynomial_features  # Copy polynomial features
                temp_tps._alpha_per_axis = self._alpha_per_axis  # Copy alpha per axis
                temp_tps._alpha_scaling = self._alpha_scaling  # Copy alpha scaling
                temp_tps._fitted = True
                
                Y_pred_all = temp_tps.transform(X)
                residuals = torch.norm(Y - Y_pred_all, dim=1)  # (n,)
                
                # Count inliers
                inlier_mask = residuals < self.ransac_threshold
                inlier_count = inlier_mask.sum().item()
                
                # Store iteration info
                iteration_info = {
                    'iteration': iteration + 1,
                    'sample_indices': sample_indices.cpu().tolist(),
                    'inlier_count': inlier_count,
                    'inlier_ratio': inlier_count / n,
                    'max_residual': residuals.max().item(),
                    'mean_residual': residuals.mean().item()
                }
                ransac_history.append(iteration_info)
                
                # Update best model
                if inlier_count > best_inlier_count:
                    best_inlier_count = inlier_count
                    best_parameters = parameters_sample.clone()
                    best_inlier_mask = inlier_mask.clone()
                
                # Early stopping based on probability
                if inlier_count > 0:
                    inlier_ratio = inlier_count / n
                    if inlier_ratio > 0.5:  # If more than 50% inliers
                        # Calculate probability of finding a better model
                        prob_better = (1 - inlier_ratio ** min_samples) ** (iteration + 1)
                        if prob_better < (1 - self.ransac_stop_probability):
                            break
                            
            except Exception as e:
                # If fitting fails on sample, continue to next iteration
                continue
        
        # If no good model found, fall back to standard fitting
        if best_parameters is None:
            best_parameters = self._fit_standard(phi, X_p, alpha_reg, Y)
            best_inlier_mask = torch.ones(n, dtype=torch.bool, device=self.device)
            best_inlier_count = n
        else:
            # Always refit on full dataset for consistent parameter size
            # Use the best inlier mask to weight the fitting
            try:
                # Create weighted system based on inlier mask
                weights = best_inlier_mask.float().unsqueeze(1).expand_as(Y)
                W_sqrt = torch.sqrt(weights)
                
                # Weight the data
                Y_weighted = W_sqrt * Y
                mean_weights_sqrt = W_sqrt.mean(dim=1, keepdim=True)
                phi_weighted = phi * mean_weights_sqrt
                X_p_weighted = X_p * mean_weights_sqrt
                
                # Fit with weighted system
                eps_reg = max(self.eps, 1e-8)
                A_weighted = torch.vstack([
                    torch.hstack([phi_weighted + alpha_reg + eps_reg * torch.eye(n, dtype=X_p.dtype, device=self.device), X_p_weighted]),
                    torch.hstack([X_p.T, eps_reg * torch.eye(d_p, dtype=X_p.dtype, device=self.device)])
                ])
                B_weighted = torch.vstack([Y_weighted, torch.zeros((d_p, v), dtype=X_p.dtype, device=self.device)])
                
                best_parameters = torch.linalg.solve(A_weighted, B_weighted)
            except Exception:
                # If weighted fitting fails, fall back to standard fitting
                best_parameters = self._fit_standard(phi, X_p, alpha_reg, Y)
        
        return best_parameters, ransac_history

    def _predict_from_parameters(self, phi: torch.Tensor, X_p: torch.Tensor, 
                               parameters: torch.Tensor) -> torch.Tensor:
        """Predict Y values from parameters without using transform method"""
        n, d_p = X_p.shape
        n_params, v = parameters.shape
        
        # Split parameters into RBF weights and polynomial coefficients
        W = parameters[:n]  # (n, v)
        C = parameters[n:]  # (d_p, v)
        
        # Compute prediction: Y = phi @ W + X_p @ C
        Y_pred = phi @ W + X_p @ C
        return Y_pred

    def transform(self, X: torch.Tensor) -> torch.Tensor:
        """Apply the mapping to X (interpolate)

        It returns f(X)

        Args:
            X (torch.Tensor): Set of points to interpolate
                Shape: (n', d)

        Returns:
            torch.Tensor: Interpolated values of the set of points
                Shape: (n', v)

        """
        assert self._fitted, "Needs to be fitted first."

        X = X.to(self.device)
        X = _ensure_2d(X)
        assert X.shape[1] == self.control_points.shape[1], "The number of features do not match training data"

        # Compute radial distances
        phi = self._radial_distance(X)  # (n', n)

        # Polynomial expansion
        X_p = self._polynomial_features.transform(X)  # (n', d_p)

        # Compute f(X)
        X_aug = torch.hstack([phi, X_p])  # (n', (n + d_p))
        return X_aug @ self.parameters  # (n', v)

    def _radial_distance(self, X: torch.Tensor) -> torch.Tensor:
        """Compute the pairwise RBF values for the given points to the control points

        Args:
            X (torch.Tensor): Points to be interpolated
                Shape: (n', d)

        Returns:
            torch.Tensor: The RBF evaluated for each point from a control point (K(X))
                Shape: (n', n)
        """
        # Apply per-axis scaling if applicable
        if self._alpha_scaling is not None:
            # Scale coordinates by per-axis factors (higher alpha = less influence)
            X_scaled = X * self._alpha_scaling.unsqueeze(0)  # (n', d)
            control_scaled = self.control_points * self._alpha_scaling.unsqueeze(0)  # (n, d)
        else:
            X_scaled = X
            control_scaled = self.control_points
        
        # Don't use mm for euclid dist, lots of imprecision comes from it (Will be a bit slower)
        dist = torch.cdist(X_scaled, control_scaled, compute_mode="donot_use_mm_for_euclid_dist")

        power = self.order * 2 - self.control_points.shape[-1]

        # As negatif power leads to ill-defined RBF at r = 0
        # We use the TPS RBF r^2 log r, though it is not optimal
        if power <= 0 or self.enforce_tps_kernel:
            power = 2  # Use r^2 log r (TPS kernel)

        if power % 2:  # Odd
            return dist**power

        # Even
        dist[dist == 0] = 1  # phi(r) = r^power log(r) ->  (phi(0) = 0)
        return dist**power * torch.log(dist)

    def _process_alpha_parameter(self, alpha, d: int) -> torch.Tensor:
        """Process alpha parameter to handle both scalar and per-axis values
        
        Args:
            alpha: Either a scalar (float) or per-axis values (tensor of shape (d,))
            d: Number of input dimensions
            
        Returns:
            torch.Tensor: Per-axis alpha values of shape (d,)
        """
        if isinstance(alpha, (int, float)):
            # Scalar alpha - apply uniformly to all dimensions
            return torch.full((d,), float(alpha), dtype=torch.float32, device=self.device)
        elif isinstance(alpha, torch.Tensor):
            if alpha.shape == (d,):
                return alpha.to(self.device)
            elif alpha.shape == (1,):
                return torch.full((d,), float(alpha.item()), dtype=torch.float32, device=self.device)
            else:
                raise ValueError(f"Alpha tensor must have shape ({d},) or (1,), got {alpha.shape}")
        else:
            raise ValueError("Alpha must be a scalar or tensor")

    def _compute_per_axis_regularization(self, X: torch.Tensor) -> torch.Tensor:
        """Compute per-axis regularization matrix
        
        For per-axis alpha, we apply regularization through coordinate scaling in the
        RBF distance computation. Here we compute the diagonal regularization term
        which is applied uniformly. The per-axis effect comes from the coordinate scaling.
        
        Args:
            X: Control points of shape (n, d)
            
        Returns:
            torch.Tensor: Regularization matrix of shape (n, n)
        """
        n, d = X.shape
        
        if torch.all(self._alpha_per_axis == self._alpha_per_axis[0]):
            # All alpha values are the same - use simple diagonal regularization
            alpha_value = self._alpha_per_axis[0]
            return alpha_value * torch.eye(n, dtype=X.dtype, device=self.device)
        
        # For per-axis alpha, the main effect comes from coordinate scaling in _radial_distance
        # Here we use a geometric mean of alpha values for the diagonal regularization
        # This ensures the regularization strength reflects all axes
        alpha_mean = torch.prod(self._alpha_per_axis) ** (1.0 / d)
        
        return alpha_mean * torch.eye(n, dtype=X.dtype, device=self.device)

    def _compute_robust_weights(self, residuals: torch.Tensor) -> torch.Tensor:
        """Compute robust weights based on residuals using the specified loss function
        
        Args:
            residuals: Residuals of shape (n, v)
            
        Returns:
            torch.Tensor: Weights of shape (n, v)
        """
        abs_residuals = torch.abs(residuals)
        
        if self.loss_function == "huber":
            return self._huber_weights(abs_residuals)
        elif self.loss_function == "tukey":
            return self._tukey_weights(abs_residuals)
        elif self.loss_function == "cauchy":
            return self._cauchy_weights(abs_residuals)
        else:
            raise ValueError(f"Unknown loss function: {self.loss_function}")
    
    def _huber_weights(self, abs_residuals: torch.Tensor) -> torch.Tensor:
        """Compute Huber weights
        
        w(r) = min(1, threshold / |r|)
        
        Args:
            abs_residuals: Absolute residuals
            
        Returns:
            torch.Tensor: Huber weights
        """
        threshold = self.huber_threshold
        weights = torch.minimum(torch.ones_like(abs_residuals), 
                               threshold / (abs_residuals + 1e-8))
        return weights
    
    def _tukey_weights(self, abs_residuals: torch.Tensor) -> torch.Tensor:
        """Compute Tukey (bisquare) weights
        
        w(r) = (1 - (r/c)^2)^2 if |r| <= c, else 0
        
        Args:
            abs_residuals: Absolute residuals
            
        Returns:
            torch.Tensor: Tukey weights
        """
        c = self.tukey_c
        ratio = abs_residuals / c
        weights = torch.where(ratio <= 1.0, 
                             (1 - ratio**2)**2, 
                             torch.zeros_like(abs_residuals))
        return weights
    
    def _cauchy_weights(self, abs_residuals: torch.Tensor) -> torch.Tensor:
        """Compute Cauchy weights
        
        w(r) = 1 / (1 + r^2)
        
        Args:
            abs_residuals: Absolute residuals
            
        Returns:
            torch.Tensor: Cauchy weights
        """
        return 1.0 / (1.0 + abs_residuals**2)

    def _compute_outlier_info(self, X: torch.Tensor, Y: torch.Tensor, 
                             outlier_threshold: float = 0.5) -> dict:
        """Compute outlier information (internal method used by fit)"""
        # Compute residuals and weights
        Y_pred = self.transform(X)
        residuals = Y - Y_pred
        
        if self.loss_function == "ransac":
            # For RANSAC, outliers are determined by residual threshold
            residual_norms = torch.norm(residuals, dim=1)
            outlier_mask = residual_norms > self.ransac_threshold
            outlier_indices = torch.where(outlier_mask)[0].tolist()
            # Create binary weights (1 for inliers, 0 for outliers)
            weights = (~outlier_mask).float().unsqueeze(1).expand_as(residuals)
            mean_weights = weights.mean(dim=1)  # For RANSAC, this is binary (0 or 1)
        else:
            # For IRLS methods, use robust weights
            weights = self._compute_robust_weights(residuals)
            # Determine outliers based on weight threshold
            mean_weights = weights.mean(dim=1)  # Average weight across output dimensions
            outlier_mask = mean_weights < outlier_threshold
            outlier_indices = torch.where(outlier_mask)[0].tolist()
        
        # Compute statistics
        weight_stats = {
            'mean': weights.mean().item(),
            'std': weights.std().item(),
            'min': weights.min().item(),
            'max': weights.max().item(),
            'median': weights.median().item(),
            'q25': weights.quantile(0.25).item(),
            'q75': weights.quantile(0.75).item()
        }
        
        residual_stats = {
            'mean': residuals.mean().item(),
            'std': residuals.std().item(),
            'min': residuals.min().item(),
            'max': residuals.max().item(),
            'median': residuals.median().item(),
            'q25': residuals.quantile(0.25).item(),
            'q75': residuals.quantile(0.75).item(),
            'rmse': torch.sqrt(torch.mean(residuals**2)).item()
        }
        
        # Detailed outlier information
        outlier_info = []
        for idx in outlier_indices:
            outlier_data = {
                'index': idx,
                'coordinates': X[idx].cpu().numpy().tolist(),
                'observed_value': Y[idx].cpu().numpy().tolist(),
                'predicted_value': Y_pred[idx].cpu().numpy().tolist(),
                'residual': residuals[idx].cpu().numpy().tolist(),
                'weight': weights[idx].cpu().numpy().tolist(),
                'mean_weight': mean_weights[idx].item()
            }
            outlier_info.append(outlier_data)
        
        return {
            'weights': weights,
            'residuals': residuals,
            'outlier_mask': outlier_mask,
            'outlier_indices': outlier_indices,
            'outlier_count': len(outlier_indices),
            'outlier_ratio': len(outlier_indices) / len(X),
            'weight_stats': weight_stats,
            'residual_stats': residual_stats,
            'outlier_info': outlier_info,
            'threshold_used': outlier_threshold,
            'loss_function': self.loss_function if self.robust_fitting else 'none'
        }

    def get_iteration_history(self) -> list:
        """Get the history of iterations (IRLS or RANSAC)
        
        Returns:
            list: List of dictionaries containing iteration information.
                For IRLS: iteration, parameter_change, max_residual, mean_weight
                For RANSAC: iteration, sample_indices, inlier_count, inlier_ratio, max_residual, mean_residual
                Empty list if robust_fitting=False or if fit() hasn't been called yet.
        """
        if self.loss_function == "ransac":
            return self._ransac_history.copy() if hasattr(self, '_ransac_history') else []
        else:
            return self._iteration_history.copy() if hasattr(self, '_iteration_history') else []

    def get_outlier_weights(self, X: torch.Tensor, Y: torch.Tensor) -> torch.Tensor:
        """Get the robust weights for given data points
        
        This method computes the weights that would be assigned to each data point
        if robust fitting were used. Useful for identifying outliers.
        
        Args:
            X (torch.Tensor): Control points. Shape: (n, d)
            Y (torch.Tensor): Values. Shape: (n, v)
            
        Returns:
            torch.Tensor: Weights for each data point. Shape: (n, v)
            
        Raises:
            AssertionError: If the model hasn't been fitted yet
        """
        assert self._fitted, "Model must be fitted first"
        
        X = X.to(self.device)
        Y = Y.to(self.device)
        X = _ensure_2d(X)
        Y = _ensure_2d(Y)
        
        # Compute residuals using current model
        Y_pred = self.transform(X)
        residuals = Y - Y_pred
        
        # Compute robust weights
        return self._compute_robust_weights(residuals)

    def get_outlier_analysis(self, X: torch.Tensor, Y: torch.Tensor, 
                            outlier_threshold: float = 0.5) -> dict:
        """Get detailed analysis of outliers and weights
        
        This method provides comprehensive information about outliers detected
        by the robust fitting process, including statistics and classifications.
        
        Args:
            X (torch.Tensor): Control points. Shape: (n, d)
            Y (torch.Tensor): Values. Shape: (n, v)
            outlier_threshold (float): Weight threshold below which points are 
                considered outliers. Default: 0.5
                
        Returns:
            dict: Dictionary containing detailed outlier analysis with keys:
                - 'weights': torch.Tensor of shape (n, v) - robust weights
                - 'residuals': torch.Tensor of shape (n, v) - residuals
                - 'outlier_mask': torch.Tensor of shape (n,) - boolean mask for outliers
                - 'outlier_indices': list of outlier indices
                - 'outlier_count': int - number of outliers
                - 'outlier_ratio': float - proportion of outliers
                - 'weight_stats': dict with weight statistics
                - 'residual_stats': dict with residual statistics
                - 'outlier_info': list of dicts with detailed outlier information
                
        Raises:
            AssertionError: If the model hasn't been fitted yet
        """
        assert self._fitted, "Model must be fitted first"
        
        X = X.to(self.device)
        Y = Y.to(self.device)
        X = _ensure_2d(X)
        Y = _ensure_2d(Y)
        
        return self._compute_outlier_info(X, Y, outlier_threshold)

    def get_fitting_summary(self) -> dict:
        """Get summary of the fitting process
        
        Returns comprehensive information about the fitting process,
        including convergence details and model parameters.
        
        Returns:
            dict: Dictionary containing fitting summary with keys:
                - 'robust_fitting': bool - whether robust fitting was used
                - 'loss_function': str - loss function used
                - 'converged': bool - whether fitting converged
                - 'iterations': int - number of iterations
                - 'final_param_change': float - final parameter change
                - 'convergence_threshold': float - threshold used
                - 'model_parameters': dict with model configuration
                - 'iteration_history': list of iteration details
                
        Raises:
            AssertionError: If the model hasn't been fitted yet
        """
        assert self._fitted, "Model must be fitted first"
        
        # Determine convergence
        converged = True
        final_param_change = 0.0
        iterations = 0
        
        if self.loss_function == "ransac":
            if hasattr(self, '_ransac_history') and self._ransac_history:
                iterations = len(self._ransac_history)
                final_param_change = 0.0  # RANSAC doesn't track parameter changes
                converged = True  # RANSAC always "converges" when it finds a good model
            else:
                converged = False
        else:
            if hasattr(self, '_iteration_history') and self._iteration_history:
                iterations = len(self._iteration_history)
                final_param_change = self._iteration_history[-1]['parameter_change']
                converged = final_param_change < self.convergence_threshold
            elif self.robust_fitting:
                converged = False  # Should have iteration history if robust fitting
        
        return {
            'robust_fitting': self.robust_fitting,
            'loss_function': self.loss_function if self.robust_fitting else 'none',
            'converged': converged,
            'iterations': iterations,
            'final_param_change': final_param_change,
            'convergence_threshold': self.convergence_threshold,
            'max_iterations': self.max_iterations,
            'model_parameters': {
                'alpha': self.alpha,
                'order': self.order,
                'enforce_tps_kernel': self.enforce_tps_kernel,
                'device': str(self.device),
                'huber_threshold': self.huber_threshold,
                'tukey_c': self.tukey_c
            },
            'iteration_history': self.get_iteration_history(),
            'data_shape': {
                'n_points': self.control_points.shape[0],
                'n_dimensions': self.control_points.shape[1],
                'n_outputs': self.parameters.shape[1] if self.parameters.numel() > 0 else 0
            }
        }


def _ensure_2d(tensor: torch.Tensor) -> torch.Tensor:
    """Ensure that tensor is a 2d tensor

    In case of 1d tensor, let's expand the last dim
    """
    assert tensor.ndim in (1, 2)

    # Expand last dim in order to interpret this as (n, 1) points
    if tensor.ndim == 1:
        tensor = tensor[:, None]

    return tensor
