"""Introduction artefact: bias-variance decomposition check.

Original teaching artefact for the Advanced Machine Learning Introduction.
For a single estimator at one fixed point, expected squared error
decomposes into squared bias + variance + irreducible noise.
Hand-checkable example: true value 10; predictions 6, 8, 8, 9, 9;
noise variance 2. Squared bias 4, variance 1.2, total 7.2.
"""
import numpy as np

TRUE_VALUE = 10.0
PREDICTIONS = np.array([6.0, 8.0, 8.0, 9.0, 9.0])
NOISE_VARIANCE = 2.0


def decompose(true_value, predictions, noise_variance):
    mean_pred = float(np.mean(predictions))
    bias_sq = (mean_pred - true_value) ** 2
    variance = float(np.mean((predictions - mean_pred) ** 2))
    total = bias_sq + variance + noise_variance
    return bias_sq, variance, total


if __name__ == "__main__":
    b, v, t = decompose(TRUE_VALUE, PREDICTIONS, NOISE_VARIANCE)
    print(f"squared bias: {b}")
    print(f"variance: {v}")
    print(f"total expected squared error: {t}")
    assert abs(b - 4.0) < 1e-9
    assert abs(v - 1.2) < 1e-9
    assert abs(t - 7.2) < 1e-9
    print("OK: decomposition checks out (4 + 1.2 + 2 = 7.2)")
