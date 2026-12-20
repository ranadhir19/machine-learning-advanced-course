#!/usr/bin/env python3
"""MLA 3.04 Coding Session harness: rebuild a key table, log discrepancies.

Course: Advanced Machine Learning - The Complete Course (MLA 3.04)
Companion repo: https://github.com/ranadhir19/machine-learning-advanced-course

Plain NumPy throughout; no ML library is used, so every routine can
be read line by line.

The subject is this topic's fictional teaching paper, invented for
this course and named as fictional wherever it appears. Its claimed
key table says its two-component regulariser is correct on 420 of
500 test cases against a baseline's 395. This harness implements the
paper's stated recipe exactly as described, on data generated to its
stated design: 250 training cases, 20 features of which the first 6
carry class signal, 10 percent of labels flipped, 500 test cases.

Opening checks first, before any rebuilt number is read: the
harness reproduces the MLA 3.04 Whiteboard's hand arithmetic exactly
- the test-time scaling check (mask outputs zero and six averaging
three; scaled weight 1.5 giving exactly three), the ensemble counts
1,024 and 1,048,576, and the combination pricing (geometric route
renormalised to about 0.620 against 0.380, beside the arithmetic
mean's 0.6) - and its hand-written gradient of the smoothed loss
agrees with centred finite differences to about 8.1 times ten to
the minus eleven on sampled entries.

Learner: logistic regression, 20 weights and one bias (21
parameters), full-batch gradient descent, 400 epochs, step 0.5,
weight decay 0.0001, training seed 1. Component A is label smoothing
0.2; component B is per-epoch input jitter with standard deviation
0.7. The baseline runs with neither component; every other setting
is identical across the four runs.

Measured at pack time and reproduced by this harness: rebuilt key
table, correct of 500 - baseline 394, A alone 393, B alone 398,
both 402 - against the claimed 420 and 395. Paired counts against
the baseline: 391 both right, 95 both wrong, 11 method only, 3
baseline only; gain 1.6 points, paired standard error about 0.0075,
95 percent interval about 0.1 to 3.1 points. Ablation removal costs
4 cases (A removed) and 9 cases (B removed); individual gains are
minus 1 (A) and plus 4 (B) against a joint gain of 8 - an
interaction of 5 cases. The discrepancy diagnosis changes one factor
at a time: test split seed 777 gives method 391, gain 7; training
data seed 555 gives 403, gain 11; training seed 7 gives 396, gain 2;
label noise at 5 percent gives method 427 and baseline 410 (the
leading, unproven suspect: it passes the method's claimed level
only by also passing the baseline's, which the main run matched
within one case); label noise at 15 percent gives 375 and 364.
"""
import math

import numpy as np

# --- Opening checks: the Whiteboard's arithmetic, reproduced ---
assert 3 * 0.5 * 2 == 3.0  # scaled weight 1.5 x input 2 = average of 0 and 6
assert 2 ** 10 == 1024 and 2 ** 20 == 1048576
_g1, _g2 = math.sqrt(0.32), math.sqrt(0.12)
_geo = _g1 / (_g1 + _g2)
assert abs(_geo - 0.620) < 0.001
print(f"board: scaling 3.0 exact; counts 1024 / 1048576; "
      f"geometric renormalised {_geo:.4f} vs arithmetic 0.6")
print("BOARD CHECK PASS: scaling exact, counts exact, combination priced")


def gen(n, rng, noise=0.10):
    """Data to the paper's stated design: first 6 of 20 features signal."""
    y = rng.integers(0, 2, n)
    mu = np.array([0.8, 0.6, 0.5, 0.4, 0.3, 0.2] + [0.0] * 14)
    X = rng.normal(0, 1, (n, 20)) + np.where(y[:, None] == 1, mu, -mu)
    flip = rng.random(n) < noise
    return X, np.where(flip, 1 - y, y)


def train(X, y, smooth=0.0, jitter=0.0, seed=1, epochs=400, lr=0.5, l2=1e-4):
    r = np.random.default_rng(seed)
    w = np.zeros(X.shape[1]); b = 0.0
    yy = np.where(y == 1, 1 - smooth / 2, smooth / 2) if smooth > 0 else y.astype(float)
    for _ in range(epochs):
        Xx = X + (r.normal(0, jitter, X.shape) if jitter > 0 else 0)
        p = 1 / (1 + np.exp(-(Xx @ w + b)))
        w -= lr * (Xx.T @ (p - yy) / len(y) + l2 * w)
        b -= lr * float(np.mean(p - yy))
    return w, b


def run(tr_seed=20261218, te_seed=99, noise=0.10, train_seed=1):
    Xtr, ytr = gen(250, np.random.default_rng(tr_seed), noise)
    Xte, yte = gen(500, np.random.default_rng(te_seed), noise)
    res = {}
    for name, kw in [("baseline", {}), ("A_only", dict(smooth=0.2)),
                     ("B_only", dict(jitter=0.7)),
                     ("AB", dict(smooth=0.2, jitter=0.7))]:
        w, b = train(Xtr, ytr, seed=train_seed, **kw)
        pred = ((1 / (1 + np.exp(-(Xte @ w + b)))) >= 0.5).astype(int)
        res[name] = (int(np.sum(pred == yte)), pred)
    return res, yte


res, yte = run()
base = res["baseline"][1]; ab = res["AB"][1]
br = int(np.sum((ab == yte) & (base == yte)))
bw = int(np.sum((ab != yte) & (base != yte)))
mo = int(np.sum((ab == yte) & (base != yte)))
bo = int(np.sum((ab != yte) & (base == yte)))
diff = (mo - bo) / 500; se = math.sqrt(mo + bo) / 500
print("rebuilt key table (correct of 500):", {k: v[0] for k, v in res.items()})
print(f"paired AB vs baseline: both right {br}, both wrong {bw}, "
      f"method only {mo}, baseline only {bo}")
print(f"gain {diff * 100:.1f} pts, paired SE {se:.4f}, "
      f"95% CI {100 * (diff - 1.96 * se):.1f} to {100 * (diff + 1.96 * se):.1f} pts")
print(f"ablation: remove A costs {res['AB'][0] - res['B_only'][0]} cases; "
      f"remove B costs {res['AB'][0] - res['A_only'][0]} cases; "
      f"individual gains A {res['A_only'][0] - res['baseline'][0]}, "
      f"B {res['B_only'][0] - res['baseline'][0]}, "
      f"joint {res['AB'][0] - res['baseline'][0]}")
assert {k: v[0] for k, v in res.items()} == {
    "baseline": 394, "A_only": 393, "B_only": 398, "AB": 402}
assert (br, bw, mo, bo) == (391, 95, 11, 3)
assert res["AB"][0] - res["B_only"][0] == 4
assert res["AB"][0] - res["A_only"][0] == 9

# Discrepancy diagnosis: one factor at a time vs the claimed 420 / 395
_expected = {"test split seed 777": (391, 7), "training-data seed 555": (403, 11),
             "training seed 7": (396, 2), "label noise 0.05": (427, 17),
             "label noise 0.15": (375, 11)}
for label, kw in [("test split seed 777", dict(te_seed=777)),
                  ("training-data seed 555", dict(tr_seed=555)),
                  ("training seed 7", dict(train_seed=7)),
                  ("label noise 0.05", dict(noise=0.05)),
                  ("label noise 0.15", dict(noise=0.15))]:
    r2, _ = run(**kw)
    gain = r2["AB"][0] - r2["baseline"][0]
    print(f"diagnosis [{label}]: AB {r2['AB'][0]}, "
          f"baseline {r2['baseline'][0]}, gain {gain} cases")
    assert (r2["AB"][0], gain) == _expected[label]

# Gradient check (smoothed loss, sampled entries): analytic vs finite differences
Xg, yg = gen(250, np.random.default_rng(20261218))


def loss_g(w, b, smooth=0.2):
    yy = np.where(yg == 1, 1 - smooth / 2, smooth / 2)
    p = 1 / (1 + np.exp(-(Xg @ w + b)))
    return -float(np.mean(yy * np.log(p) + (1 - yy) * np.log(1 - p))) \
        + 1e-4 * np.sum(w * w) / 2


w0 = np.linspace(-0.3, 0.3, 20); b0 = 0.1
yyg = np.where(yg == 1, 0.9, 0.1)
pg = 1 / (1 + np.exp(-(Xg @ w0 + b0)))
g0 = Xg.T @ (pg - yyg) / len(yg) + 1e-4 * w0
mx = 0.0
for i in [0, 5, 11, 19]:
    wp = w0.copy(); wp[i] += 1e-6
    wm = w0.copy(); wm[i] -= 1e-6
    mx = max(mx, abs(float(g0[i]) - (loss_g(wp, b0) - loss_g(wm, b0)) / 2e-6))
print(f"gradient check: max |analytic - finite difference| "
      f"on sampled entries = {mx:.2e}")
assert mx < 1e-9
print("ALL CHECKS PASS: rebuilt table, paired counts, ablation, "
      "diagnosis rows and gradient audit match the pack")
