import numpy as np

from scipy.linalg import cho_factor, cho_solve
from gaussian_process import matern_kernel


def mean_uncertainty_gp(
    x_train,
    y_train,
    x_test,
    noise_sigma=0.0
):

    length_scale = 40.0

    n = len(y_train)
    mean = np.mean(y_train)

    # Known injected measurement noise
    measurement_variance = noise_sigma ** 2

    signal_variance = max(
        np.var(y_train)
        - (1 - 1 / n) * measurement_variance,
        1.0
    )

    base_noise = 0.1 * signal_variance

    total_noise = (
        base_noise + measurement_variance
    )

    # Training covariance
    K = matern_kernel(
        x_train,
        x_train,
        length_scale,
        signal_variance
    )

    K += (
        total_noise + 1e-8
    ) * np.eye(n)

    # Cross covariance
    K_cross = matern_kernel(
        x_train,
        x_test,
        length_scale,
        signal_variance
    )

    factor = cho_factor(K)

    alpha = cho_solve(
        factor,
        y_train - mean
    )

    # Original B5 point prediction
    prediction = mean + K_cross.T @ alpha

    # Original B5 predictive variance
    weights = cho_solve(factor, K_cross)

    original_variance = (
        signal_variance
        + base_noise
        - np.sum(K_cross * weights, axis=0)
    )

    # Variance of the estimated arithmetic mean
    mean_variance = np.sum(K) / (n ** 2)

    # Additional uncertainty contribution
    mean_uncertainty = (
        1 - np.sum(weights, axis=0)
    ) ** 2 * mean_variance

    # Adjusted total prediction variance
    adjusted_variance = (
        original_variance + mean_uncertainty
    )

    original_std = np.sqrt(
        np.maximum(original_variance, 1e-10)
    )

    adjusted_std = np.sqrt(
        np.maximum(adjusted_variance, 1e-10)
    )

    return (
        prediction,
        original_std,
        adjusted_std
    )