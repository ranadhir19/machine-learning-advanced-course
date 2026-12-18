#!/usr/bin/env python3
"""MLA 1.01 Coding Session - capacity sweep for the bias-variance decomposition.

Controlled teaching instrument, not a benchmark and not real-world data:
the true function is a known cubic, the noise level is known in advance,
and every training set is resampled from the same process, so squared
bias, variance and irreducible noise can each be estimated directly and
audited against the measured total.

Companion repo: https://github.com/ranadhir19/machine-learning-advanced-course
Lesson: MLA 1.01 Coding Session, Advanced Machine Learning - The Complete Course.
"""
import numpy as np

SEED = 20261213
NOISE_SD = 0.25
NOISE_VAR = NOISE_SD ** 2  # 0.0625, known in advance
N_TRAIN = 40
N_REPS = 400
GRID = np.linspace(-1.0, 1.0, 41)
DEGREES = [1, 2, 3, 4, 6, 9]


def true_function(x):
    return 0.8 + 1.2 * x - 2.0 * x ** 2 + 0.7 * x ** 3


def hand_example_check():
    """The Whiteboard's hand example, asserted before the sweep runs.

    True value 10; predictions 6, 8, 8, 9, 9; noise variance 2.
    Squared bias 4, variance 1.2, total 7.2.
    """
    preds = np.array([6.0, 8.0, 8.0, 9.0, 9.0])
    mean_pred = preds.mean()
    sq_bias = (mean_pred - 10.0) ** 2
    var = float(np.mean((preds - mean_pred) ** 2))
    total = sq_bias + var + 2.0
    assert abs(sq_bias - 4.0) < 1e-12, sq_bias
    assert abs(var - 1.2) < 1e-12, var
    assert abs(total - 7.2) < 1e-12, total
    print("Hand-example check passed: squared bias 4, variance 1.2, total 7.2")


def run_sweep(seed=SEED):
    rng = np.random.default_rng(seed)
    truth = true_function(GRID)
    rows = []
    for degree in DEGREES:
        preds = np.empty((N_REPS, GRID.size))
        for rep in range(N_REPS):
            x = rng.uniform(-1.0, 1.0, N_TRAIN)
            y = true_function(x) + rng.normal(0.0, NOISE_SD, N_TRAIN)
            coef = np.polyfit(x, y, degree)
            preds[rep] = np.polyval(coef, GRID)
        mean_pred = preds.mean(axis=0)
        sq_bias = float(np.mean((mean_pred - truth) ** 2))
        var = float(np.mean(preds.var(axis=0)))
        direct_mse = float(np.mean((preds - truth) ** 2))
        assert abs((sq_bias + var) - direct_mse) < 1e-9, (degree, sq_bias + var, direct_mse)
        rows.append((degree, sq_bias, var, sq_bias + var + NOISE_VAR))
    return rows


def main():
    hand_example_check()
    rows = run_sweep()
    print(f"\nCapacity sweep (seed {SEED}, {N_REPS} resamples, n={N_TRAIN}, noise var {NOISE_VAR})")
    print(f"{'degree':>6} {'sq_bias':>10} {'variance':>10} {'total_with_noise':>16}")
    for degree, sq_bias, var, total in rows:
        print(f"{degree:>6} {sq_bias:>10.3f} {var:>10.3f} {total:>16.3f}")
    print("\nNotes: no second descent appears in this instrument; degree 9 variance")
    print("is concentrated near the domain edges and is unstable under a seed change.")


if __name__ == "__main__":
    main()
