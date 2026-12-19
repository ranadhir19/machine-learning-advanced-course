#!/usr/bin/env python3
"""MLA 1.02 Coding Session - four optimisers on one quadratic valley.

Controlled teaching instrument, not a benchmark and not real-world data:
the Whiteboard's exact quadratic (curvature one along the gentle
direction, curvature ten across the steep direction, condition number
ten), started at ten and two with loss seventy, exact gradients, no
noise. Before any comparison runs, the harness asserts the Whiteboard's
hand-checked two-step gradient-descent trajectory in code.

Companion repo: https://github.com/ranadhir19/machine-learning-advanced-course
Lesson: MLA 1.02 Coding Session, Advanced Machine Learning - The Complete Course.
"""
import numpy as np
from scipy.optimize import minimize

START = np.array([10.0, 2.0])
CONDITION_NUMBER = 10.0
GD_STEP = 0.15
TARGETS = (0.01, 0.0001)


def loss(p):
    return 0.5 * p[0] ** 2 + 5.0 * p[1] ** 2


def grad(p):
    return np.array([p[0], 10.0 * p[1]])


def board_check():
    """The Whiteboard's trajectory, asserted before the comparison runs.

    Step size 0.15: step one is eight point five and minus one (loss
    41.125); step two is seven point two two five and zero point five
    (loss about 27.35). If these do not reproduce, nothing else runs.
    """
    p = START.copy()
    p = p - GD_STEP * grad(p)
    assert np.allclose(p, [8.5, -1.0]), p
    assert abs(loss(p) - 41.125) < 1e-12, loss(p)
    p = p - GD_STEP * grad(p)
    assert np.allclose(p, [7.225, 0.5]), p
    assert abs(loss(p) - 27.3503125) < 1e-9, loss(p)
    print("Board check passed: (8.5, -1.0) then (7.225, 0.5), losses 41.125 / 27.350")


def run_gd(steps=200):
    p = START.copy()
    traj = [p.copy()]
    for _ in range(steps):
        p = p - GD_STEP * grad(p)
        traj.append(p.copy())
    return traj


def momentum_settings(kappa=CONDITION_NUMBER):
    """Heavy-ball setting computed from the condition number, not typed in."""
    root = np.sqrt(kappa)
    step = 4.0 / (1.0 + root) ** 2
    coef = ((root - 1.0) / (root + 1.0)) ** 2
    return step, coef


def run_momentum(steps=200):
    step, coef = momentum_settings()
    p = START.copy()
    velocity = np.zeros(2)
    traj = [p.copy()]
    for _ in range(steps):
        velocity = coef * velocity - step * grad(p)
        p = p + velocity
        traj.append(p.copy())
    return traj


def run_adam(steps=300, step_size=0.5, beta1=0.9, beta2=0.999, eps=1e-8):
    p = START.copy()
    m = np.zeros(2)
    v = np.zeros(2)
    traj = [p.copy()]
    for t in range(1, steps + 1):
        g = grad(p)
        m = beta1 * m + (1.0 - beta1) * g
        v = beta2 * v + (1.0 - beta2) * g * g
        m_hat = m / (1.0 - beta1 ** t)
        v_hat = v / (1.0 - beta2 ** t)
        p = p - step_size * m_hat / (np.sqrt(v_hat) + eps)
        traj.append(p.copy())
    return traj


def first_below(traj, target):
    for i, p in enumerate(traj):
        if loss(p) < target:
            return i
    return None


def main():
    assert abs(loss(START) - 70.0) < 1e-12
    board_check()
    step_m, coef_m = momentum_settings()
    print(f"\nMomentum setting from theory: step {step_m:.3f}, coefficient {coef_m:.3f}")
    gd = run_gd()
    mom = run_momentum()
    adam = run_adam()
    res = minimize(loss, START, jac=grad, method="L-BFGS-B")
    print(f"\n{'method':>10} {'loss@10':>10} {'steps to 0.01':>14} {'steps to 0.0001':>16}")
    for name, traj in [("GD", gd), ("Momentum", mom), ("Adam", adam)]:
        print(f"{name:>10} {loss(traj[10]):>10.3f} {first_below(traj, 0.01):>14} "
              f"{first_below(traj, 0.0001):>16}")
    print(f"{'L-BFGS':>10} {'final %.3g' % res.fun:>10} {res.nit:>14} {res.nit:>16}"
          f"  (iterations; {res.nfev} function evaluations)")
    print("\nAdam's first step:", adam[1], "- both coordinates move by the step size.")
    print("Notes: step counts are not wall-clock time; this surface is deterministic")
    print("and smooth, so the comparison is silent about stochastic noise, which is")
    print("where adaptive methods earn their keep. Adam is slowest here by design of")
    print("the instrument, not by defect of the method.")


if __name__ == "__main__":
    main()
