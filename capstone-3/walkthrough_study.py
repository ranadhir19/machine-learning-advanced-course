#!/usr/bin/env python3
"""Capstone 3 walkthrough harness: reproduce, then stress-test.

Plain-NumPy logistic regression (21 parameters) on the MLA 3.04
teaching paper's stated design: 250 training cases, 20 features of
which 6 carry signal, 10 percent of labels flipped, 500 test cases,
training/data seeds 20261218 and test seed 99. The teaching paper is
fictional, invented for this course; its stated recipe is the public
code a real paper would ship.

The paper's method has two components: A, label smoothing at 0.2, and
B, input jitter at 0.7 during training. Four runs are trained: the
baseline (neither component), A only, B only, and AB (both).

Reproduction (clean test inputs): the paper claims 420 of 500 for the
method against a baseline's 395 - a claimed gain of 25 cases. The
rebuild measures baseline 394, A only 393, B only 398, AB 402: the
claimed gain rebuilds as 8 cases (1.6 points, paired interval about
0.1 to 3.1).

Extension - the stress test the paper omitted: Gaussian noise is
added to the test inputs only, at standard deviations 0.5 and 1.0,
under noise seed 4242. Nothing is retrained. The prediction recorded
before the run was that the jitter-trained method would degrade less
and its gain would grow at both levels. It failed at 0.5 (AB dropped
20 cases, the most of the four; gain 0.8 points, interval about -0.8
to 2.4) and held at 1.0 (AB 372 against baseline 358; gain 2.8 points,
interval about 1.0 to 4.6). Across five fresh test sets (seeds 100 to
104) the severe-stress gain stayed positive every time: 9, 1, 12, 12
and 15 cases, mean 9.8, against a clean-condition mean of 6.8.

Every figure above is asserted below before the harness reports
success.
"""
import math

import numpy as np

SIGNAL = np.array([0.8, 0.6, 0.5, 0.4, 0.3, 0.2] + [0.0] * 14)


def gen(n, rng, noise=0.10):
    y = rng.integers(0, 2, n)
    X = rng.normal(0, 1, (n, 20)) + np.where(y[:, None] == 1, SIGNAL, -SIGNAL)
    flip = rng.random(n) < noise
    return X, np.where(flip, 1 - y, y)


def train(X, y, smooth=0.0, jitter=0.0, seed=1, epochs=400, lr=0.5, l2=1e-4):
    r = np.random.default_rng(seed)
    w = np.zeros(X.shape[1])
    b = 0.0
    yy = np.where(y == 1, 1 - smooth / 2, smooth / 2) if smooth > 0 else y.astype(float)
    for _ in range(epochs):
        Xx = X + (r.normal(0, jitter, X.shape) if jitter > 0 else 0)
        p = 1 / (1 + np.exp(-(Xx @ w + b)))
        w -= lr * (Xx.T @ (p - yy) / len(y) + l2 * w)
        b -= lr * float(np.mean(p - yy))
    return w, b


def correct(w, b, X, y):
    pred = ((1 / (1 + np.exp(-(X @ w + b)))) >= 0.5).astype(int)
    return int(np.sum(pred == y)), pred


def paired(p_method, p_base, y):
    both_right = int(np.sum((p_method == y) & (p_base == y)))
    both_wrong = int(np.sum((p_method != y) & (p_base != y)))
    method_only = int(np.sum((p_method == y) & (p_base != y)))
    base_only = int(np.sum((p_method != y) & (p_base == y)))
    gain = (method_only - base_only) / len(y)
    se = math.sqrt(method_only + base_only) / len(y) if method_only + base_only else 0.0
    return both_right, both_wrong, method_only, base_only, gain, se


def main():
    Xtr, ytr = gen(250, np.random.default_rng(20261218), 0.10)
    Xte, yte = gen(500, np.random.default_rng(99), 0.10)

    models = {}
    for name, kw in [("baseline", {}), ("A_only", dict(smooth=0.2)),
                     ("B_only", dict(jitter=0.7)),
                     ("AB", dict(smooth=0.2, jitter=0.7))]:
        w, b = train(Xtr, ytr, seed=1, **kw)
        models[name] = (w, b)
        c, _ = correct(w, b, Xte, yte)
        print(f"REPRO clean {name}: {c}/500")

    clean = {n: correct(*models[n], Xte, yte)[0] for n in models}
    assert clean == {"baseline": 394, "A_only": 393, "B_only": 398, "AB": 402}, clean

    _, p_base = correct(*models["baseline"], Xte, yte)
    _, p_ab = correct(*models["AB"], Xte, yte)
    br, bw, mo, bo, gain, se = paired(p_ab, p_base, yte)
    print(f"paired clean: both right {br}, both wrong {bw}, method only {mo}, "
          f"baseline only {bo}; gain {gain * 100:.1f} pts, "
          f"95% CI {100 * (gain - 1.96 * se):.1f} to {100 * (gain + 1.96 * se):.1f}")
    assert (br, bw, mo, bo) == (391, 95, 11, 3)

    expected_stress = {0.5: {"baseline": 378, "A_only": 378, "B_only": 384, "AB": 382},
                       1.0: {"baseline": 358, "A_only": 361, "B_only": 368, "AB": 372}}
    for sd in (0.5, 1.0):
        rng = np.random.default_rng(4242)
        Xn = Xte + rng.normal(0, sd, Xte.shape)
        print(f"--- stress sd={sd}")
        res = {}
        for name, (w, b) in models.items():
            c, _ = correct(w, b, Xn, yte)
            res[name] = c
            print(f"  {name}: {c}/500 (drop {clean[name] - c})")
        assert res == expected_stress[sd], res
        _, pb2 = correct(*models["baseline"], Xn, yte)
        _, pab2 = correct(*models["AB"], Xn, yte)
        br, bw, mo, bo, gain, se = paired(pab2, pb2, yte)
        print(f"  paired AB vs base under stress: both right {br}, both wrong {bw}, "
              f"method only {mo}, baseline only {bo}; gain {gain * 100:.1f} pts, "
              f"95% CI {100 * (gain - 1.96 * se):.1f} to {100 * (gain + 1.96 * se):.1f}")
        if sd == 1.0:
            assert (br, bw, mo, bo) == (354, 124, 18, 4)

    print("--- robustness sd=1.0 across 5 fresh test sets")
    gains, gains_clean = [], []
    for i, ts in enumerate([100, 101, 102, 103, 104]):
        Xt, yt = gen(500, np.random.default_rng(ts), 0.10)
        rng = np.random.default_rng(900 + i)
        Xn = Xt + rng.normal(0, 1.0, Xt.shape)
        cb, _ = correct(*models["baseline"], Xn, yt)
        cab, _ = correct(*models["AB"], Xn, yt)
        gains.append(cab - cb)
        cbc, _ = correct(*models["baseline"], Xt, yt)
        cac, _ = correct(*models["AB"], Xt, yt)
        gains_clean.append(cac - cbc)
        print(f"  test seed {ts}: baseline {cb}, AB {cab}, gain {cab - cb} cases")
    print(f"robustness gains (cases): {gains}, mean {np.mean(gains):.1f}, "
          f"min {min(gains)}, max {max(gains)}")
    print(f"clean gains on same 5 sets (cases): {gains_clean}, mean {np.mean(gains_clean):.1f}")
    assert gains == [9, 1, 12, 12, 15] and gains_clean == [14, 6, 5, 7, 2]

    print("walkthrough_study: OK - reproduction, both stress levels and the "
          "five-set robustness check match the Capstone 3 pack table exactly")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
