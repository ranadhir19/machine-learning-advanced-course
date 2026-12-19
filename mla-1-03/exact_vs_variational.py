#!/usr/bin/env python3
"""MLA 1.03 Coding Session harness: exact Bayesian linear regression
against a mean-field variational approximation on the same data.

Design (stated, none searched for effect):
- Twenty inputs on the equally spaced grid from 0 to 2 inclusive.
  The grid is deliberately uncentred: it induces the strong posterior
  correlation between intercept and slope that the lesson measures.
- Generating values: intercept -0.3, slope 0.8, noise standard
  deviation 0.5. Seed 20261214 (NumPy default generator).
- Prior: each weight independent Gaussian, mean 0, variance 1.
- The noise variance 0.25 is told to both methods. That is a stated
  simplification; in a real study the noise level would itself be
  inferred.

Pre-approximation assertions (the variational comparison does not run
if either fails):
1. The closed-form posterior agrees with a brute-force posterior
   computed on a fine two-dimensional grid over the two weights.
2. The log evidence computed through the exact posterior (the ELBO
   identity at the exact distribution) agrees with the log evidence
   computed directly from the marginal distribution of the responses.

Methods: exact closed-form posterior; mean-field factorised Gaussian
fitted by coordinate ascent until the bound's increase falls below
1e-10; a full-covariance Gaussian family as a control (its bound meets
the log evidence, locating any mean-field shortfall in the family,
not the optimiser).
"""
import numpy as np

SEED = 20261214
N = 20
TRUE_W = np.array([-0.3, 0.8])
NOISE_SD = 0.5
NOISE_VAR = NOISE_SD ** 2
PRIOR_VAR = 1.0


def make_data():
    rng = np.random.default_rng(SEED)
    x = np.linspace(0.0, 2.0, N)
    X = np.column_stack([np.ones_like(x), x])
    y = X @ TRUE_W + rng.normal(0.0, NOISE_SD, size=N)
    return x, X, y


def exact_posterior(X, y):
    prec = np.eye(2) / PRIOR_VAR + X.T @ X / NOISE_VAR
    cov = np.linalg.inv(prec)
    mean = cov @ (X.T @ y / NOISE_VAR)
    return mean, cov


def log_evidence_marginal(X, y):
    C = X @ X.T * PRIOR_VAR + NOISE_VAR * np.eye(len(y))
    sign, logdet = np.linalg.slogdet(C)
    assert sign > 0
    return -0.5 * (len(y) * np.log(2 * np.pi) + logdet + y @ np.linalg.solve(C, y))


def elbo_gaussian(X, y, mean, cov):
    """ELBO of a full-covariance Gaussian q against this model."""
    n = len(y)
    resid = y - X @ mean
    e_loglik = -0.5 * n * np.log(2 * np.pi * NOISE_VAR) \
        - 0.5 * (resid @ resid + np.trace(X.T @ X @ cov)) / NOISE_VAR
    sign, logdet_q = np.linalg.slogdet(cov)
    kl = 0.5 * (np.trace(cov) / PRIOR_VAR + mean @ mean / PRIOR_VAR - 2
                + np.log(PRIOR_VAR ** 2) - logdet_q)
    return e_loglik - kl


def grid_posterior(X, y):
    g = np.linspace(-1.5, 1.5, 601)
    W0, W1 = np.meshgrid(g, g, indexing="ij")
    W = np.stack([W0.ravel(), W1.ravel()], axis=1)
    logp = -0.5 * np.sum((y[None, :] - W @ X.T) ** 2, axis=1) / NOISE_VAR \
        - 0.5 * np.sum(W ** 2, axis=1) / PRIOR_VAR
    p = np.exp(logp - logp.max())
    p /= p.sum()
    mean = p @ W
    d = W - mean
    cov = (d * p[:, None]).T @ d
    return mean, cov


def mean_field(X, y):
    """Coordinate-ascent factorised Gaussian. Returns means, variances, bound."""
    n, d = X.shape
    prec = 1.0 / PRIOR_VAR + np.sum(X ** 2, axis=0) / NOISE_VAR
    var = 1.0 / prec
    m = np.zeros(d)
    prev = -np.inf
    for _ in range(100000):
        for j in range(d):
            others = X @ m - X[:, j] * m[j]
            m[j] = (X[:, j] @ (y - others) / NOISE_VAR) * var[j]
        resid = y - X @ m
        e_loglik = -0.5 * n * np.log(2 * np.pi * NOISE_VAR) \
            - 0.5 * (resid @ resid + np.sum(np.sum(X ** 2, axis=0) * var)) / NOISE_VAR
        kl = 0.5 * np.sum(var / PRIOR_VAR + m ** 2 / PRIOR_VAR - 1
                          - np.log(var / PRIOR_VAR))
        bound = e_loglik - kl
        if bound - prev < 1e-10:
            break
        prev = bound
    return m, var, bound


def kl_gaussians(m0, S0, m1, S1):
    """KL(q0 || q1) for Gaussians with means/covariances (m0,S0), (m1,S1)."""
    d = len(m0)
    inv1 = np.linalg.inv(S1)
    return 0.5 * (np.trace(inv1 @ S0) + (m1 - m0) @ inv1 @ (m1 - m0) - d
                  + np.log(np.linalg.det(S1) / np.linalg.det(S0)))


def pred_sd(phi, cov):
    return float(np.sqrt(phi @ cov @ phi))


def main():
    x, X, y = make_data()
    mean, cov = exact_posterior(X, y)
    sd = np.sqrt(np.diag(cov))
    corr = cov[0, 1] / (sd[0] * sd[1])

    gm, gcov = grid_posterior(X, y)
    assert np.max(np.abs(gm - mean)) < 2e-3, (gm, mean)
    assert np.max(np.abs(gcov - cov)) < 2e-3, (gcov, cov)
    print("Assertion 1 passed: closed-form posterior matches the grid posterior.")

    ev_marginal = log_evidence_marginal(X, y)
    ev_elbo = elbo_gaussian(X, y, mean, cov)
    assert abs(ev_marginal - ev_elbo) < 1e-8, (ev_marginal, ev_elbo)
    print("Assertion 2 passed: log evidence agrees by both routes "
          f"({ev_marginal:.3f}).")

    m_mf, var_mf, bound = mean_field(X, y)
    sd_mf = np.sqrt(var_mf)
    cov_mf = np.diag(var_mf)
    kl_direct = kl_gaussians(m_mf, cov_mf, mean, cov)
    gap = ev_marginal - bound
    assert abs(gap - kl_direct) < 1e-6, (gap, kl_direct)

    control_bound = elbo_gaussian(X, y, mean, cov)
    assert abs(control_bound - ev_marginal) < 1e-8

    print()
    print(f"{'Quantity':<38}{'Exact':>12}{'Mean-field':>12}")
    print(f"{'Intercept mean':<38}{mean[0]:>12.3f}{m_mf[0]:>12.3f}")
    print(f"{'Slope mean':<38}{mean[1]:>12.3f}{m_mf[1]:>12.3f}")
    print(f"{'Intercept SD':<38}{sd[0]:>12.3f}{sd_mf[0]:>12.3f}")
    print(f"{'Slope SD':<38}{sd[1]:>12.3f}{sd_mf[1]:>12.3f}")
    print(f"{'Weight correlation':<38}{corr:>12.3f}{'0 by constr.':>12}")
    print(f"{'Log evidence / bound':<38}{ev_marginal:>12.3f}{bound:>12.3f}")
    print(f"Gap (evidence - bound): {gap:.3f}, equal to the directly "
          f"computed divergence to the exact posterior ({kl_direct:.3f}).")
    print(f"Full-covariance control bound: {control_bound:.3f} "
          "(meets the evidence; the shortfall is in the family).")
    print(f"Marginal variance kept by mean-field: "
          f"{var_mf[0] / cov[0, 0]:.3f} and {var_mf[1] / cov[1, 1]:.3f} "
          "of exact.")
    for xv in (0.0, 1.0, 3.0):
        phi = np.array([1.0, xv])
        print(f"Prediction parameter SD at input {xv:.0f}: "
              f"exact {pred_sd(phi, cov):.3f}, mean-field {pred_sd(phi, cov_mf):.3f}")


if __name__ == "__main__":
    main()
