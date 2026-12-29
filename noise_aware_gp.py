import numpy as np

from scipy.linalg import cho_factor, cho_solve
from gaussian_process import matern_kernel


def noise_aware_gp(
    x_train,
    y_train,
    x_test,
    noise_sigma=0.0
):

    length_scale = 40.0

    mean = np.mean(y_train)

    n = len(y_train)

    # Separate estimated signal variance
    # from the known injected noise variance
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

    # Construct training covariance
    K = matern_kernel(
        x_train,
        x_train,
        length_scale,
        signal_variance
    )

    K += (
        total_noise + 1e-8
    ) * np.eye(n)

    # Cross-covariance
    K_cross = matern_kernel(
        x_train,
        x_test,
        length_scale,
        signal_variance
    )

    # Solve using Cholesky decomposition
    factor = cho_factor(K)

    alpha = cho_solve(
        factor, y_train - mean
    )

    prediction = mean + K_cross.T @ alpha

    v = cho_solve(factor, K_cross)

    # Uncertainty for the unperturbed test target
    prediction_variance = (
        signal_variance
        + base_noise
        - np.sum(K_cross * v, axis=0)
    )

    std = np.sqrt(
        np.maximum(prediction_variance, 1e-10)
    )

    return prediction, std