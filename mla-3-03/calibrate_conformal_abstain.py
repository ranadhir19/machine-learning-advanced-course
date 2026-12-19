#!/usr/bin/env python3
"""MLA 3.03 Coding Session harness: calibrate, cover, price the silence.

Course: Advanced Machine Learning - The Complete Course (MLA 3.03)
Companion repo: https://github.com/ranadhir19/machine-learning-advanced-course

Plain NumPy throughout; no ML library is used, so every routine can
be read line by line.

Board check first: on the MLA 3.03 Whiteboard's nineteen
nonconformity scores, the split-conformal routine must return rank
18 and threshold 0.58 at 90 percent, and rank 16 and threshold 0.47
at 80 percent. Both are asserted exactly before any at-scale result
is read.

Instrument: an original synthetic teaching instrument created for
this topic. A latent score is drawn from a normal distribution with
standard deviation 1.4; the true probability is the logistic of that
score; the frozen model states the logistic of 2.2 times the score,
so every promise it makes is systematically too confident by a named
factor. Calibration set 2,000 cases, test set 4,000 cases, both
under seed 20261218.

Measured at pack time and reproduced by this harness: fitted
temperature 2.35 against the built-in distortion 2.2 (calibration
negative log likelihood 0.6654 to 0.5577); test ECE 0.1265 raw and
0.0097 scaled, worst bin 0.1957 raw and 0.0277 scaled; test Brier
0.2068 raw and 0.1884 scaled; ranking area 0.7866 and accuracy
0.7125 under both; conformal rank 1801, thresholds 0.8695 raw and
0.6915 scaled, measured coverage 0.9048 under both with identical
sets, average set size 1.464, singletons 53.6 percent, both-label
sets 46.4 percent, empty sets zero; second-seed (777) coverage
0.9060 at average size 1.465; abstention risk 0.2875 answering
everything, 0.1768 answering 51.6 percent at confidence 0.7, 0.0794
answering 9.5 percent at confidence 0.9; singleton route answering
53.6 percent at accuracy 0.8224. Temperature scaling changes the
conformal threshold but not one prediction set, because the rank
machinery reads order, not magnitude; the harness asserts the two
set families are identical, case for case.
"""
import numpy as np

rng = np.random.default_rng(20261218)

def sigmoid(z):
    return 1 / (1 + np.exp(-z))

# --- Board check: Whiteboard's nineteen scores ---
board = np.array([0.02, 0.05, 0.07, 0.09, 0.11, 0.13, 0.16, 0.18, 0.21,
                  0.24, 0.27, 0.30, 0.34, 0.38, 0.42, 0.47, 0.52, 0.58, 0.71])
n_board = len(board)
rank90 = int(np.ceil((n_board + 1) * 0.90)); thr90 = np.sort(board)[rank90 - 1]
rank80 = int(np.ceil((n_board + 1) * 0.80)); thr80 = np.sort(board)[rank80 - 1]
print(f"BOARD: rank90={rank90} thr={thr90:.2f}  rank80={rank80} thr={thr80:.2f}")
assert rank90 == 18 and thr90 == 0.58 and rank80 == 16 and thr80 == 0.47
print("BOARD CHECK PASS: rank 18 / 0.58 at 90 percent, rank 16 / 0.47 at 80 percent")

# --- Instrument: true prob from latent z; model logit = 2.2*z (overconfident) ---
def gen(m, rng):
    z = rng.normal(0, 1.4, m)
    p = sigmoid(z)
    y = (rng.random(m) < p).astype(int)
    q = sigmoid(2.2 * z)  # frozen model's stated probability of class 1
    return z, p, y, q

z_cal, p_cal, y_cal, q_cal = gen(2000, rng)      # calibration / temperature fit set
z_test, p_test, y_test, q_test = gen(4000, rng)  # fresh test set

def ece(probs, y, bins=10):
    edges = np.linspace(0, 1, bins + 1); tot = 0.0; worst = 0.0
    for b in range(bins):
        m = (probs >= edges[b]) & (probs < edges[b + 1] if b < bins - 1 else probs <= edges[b + 1])
        if m.sum() > 0:
            gap = abs(probs[m].mean() - y[m].mean()); tot += m.mean() * gap; worst = max(worst, gap)
    return tot, worst

def brier(probs, y):
    return float(np.mean((probs - y) ** 2))

def auc(scores, y):
    order = np.argsort(scores); ranks = np.empty(len(scores)); ranks[order] = np.arange(1, len(scores) + 1)
    pos = y == 1
    return float((ranks[pos].sum() - pos.sum() * (pos.sum() + 1) / 2) / (pos.sum() * (~pos).sum()))

def nll_T(q, y, T):
    logit = np.log(q / (1 - q)) / T; pr = sigmoid(logit)
    pr = np.clip(pr, 1e-12, 1 - 1e-12)
    return float(-np.mean(y * np.log(pr) + (1 - y) * np.log(1 - pr)))

def scale(q, T):
    return sigmoid(np.log(q / (1 - q)) / T)

Ts = np.round(np.arange(0.5, 4.01, 0.05), 2)
nlls = [nll_T(q_cal, y_cal, T) for T in Ts]
Tbest = float(Ts[int(np.argmin(nlls))])
q_cal_s, q_test_s = scale(q_cal, Tbest), scale(q_test, Tbest)

print(f"TEMPERATURE: best T={Tbest:.2f} (true distortion 2.2)  NLL raw={nll_T(q_cal, y_cal, 1.0):.4f} scaled={min(nlls):.4f}")
assert abs(Tbest - 2.35) < 1e-9
assert abs(nll_T(q_cal, y_cal, 1.0) - 0.6654) < 5e-4 and abs(min(nlls) - 0.5577) < 5e-4
for name, qq in [("raw", q_test), ("scaled", q_test_s)]:
    e, w = ece(qq, y_test)
    print(f"TEST {name}: ECE={e:.4f} worstbin={w:.4f} Brier={brier(qq, y_test):.4f} AUC={auc(qq, y_test):.4f} acc={(np.where(qq >= .5, 1, 0) == y_test).mean():.4f}")
e_raw, w_raw = ece(q_test, y_test); e_s, w_s = ece(q_test_s, y_test)
assert abs(e_raw - 0.1265) < 5e-4 and abs(e_s - 0.0097) < 5e-4
assert abs(w_raw - 0.1957) < 5e-4 and abs(w_s - 0.0277) < 5e-4
assert abs(brier(q_test, y_test) - 0.2068) < 5e-4 and abs(brier(q_test_s, y_test) - 0.1884) < 5e-4
assert abs(auc(q_test, y_test) - 0.7866) < 5e-4 and abs(auc(q_test_s, y_test) - 0.7866) < 5e-4
acc_raw = (np.where(q_test >= .5, 1, 0) == y_test).mean()
acc_s = (np.where(q_test_s >= .5, 1, 0) == y_test).mean()
assert abs(acc_raw - 0.7125) < 5e-4 and acc_raw == acc_s
e_cal, w_cal = ece(q_cal, y_cal)
print(f"CAL raw: ECE={e_cal:.4f} worstbin={w_cal:.4f}")
assert abs(e_cal - 0.1254) < 5e-4

# --- Split conformal at 90%, raw and scaled ---
def conformal_sets(q_cal, y_cal, q_test, alpha=0.90):
    pc = np.where(y_cal == 1, q_cal, 1 - q_cal)  # prob of true label
    scores = 1 - pc
    m = len(scores); rank = int(np.ceil((m + 1) * alpha)); thr = np.sort(scores)[rank - 1]
    keep1 = q_test >= 1 - thr; keep0 = (1 - q_test) >= 1 - thr
    return thr, rank, keep1, keep0

def conformal_report(q_cal, y_cal, q_test, y_test, alpha=0.90):
    thr, rank, keep1, keep0 = conformal_sets(q_cal, y_cal, q_test, alpha)
    size = keep1.astype(int) + keep0.astype(int)
    cover = np.where(y_test == 1, keep1, keep0)
    return (thr, rank, float(cover.mean()), float(size.mean()),
            float((size == 1).mean()), float((size == 2).mean()), float((size == 0).mean()))

results = {}
for name, qc, qt in [("raw", q_cal, q_test), ("scaled", q_cal_s, q_test_s)]:
    thr, rank, cov, avg, s1, s2, s0 = conformal_report(qc, y_cal, qt, y_test)
    results[name] = (thr, rank, cov, avg, s1, s2, s0)
    print(f"CONFORMAL {name}: rank={rank} thr={thr:.4f} coverage={cov:.4f} avg_size={avg:.3f} single={s1:.3f} both={s2:.3f} empty={s0:.3f}")
assert results["raw"][1] == 1801 and results["scaled"][1] == 1801
assert abs(results["raw"][0] - 0.8695) < 5e-4 and abs(results["scaled"][0] - 0.6915) < 5e-4
for name in ("raw", "scaled"):
    thr, rank, cov, avg, s1, s2, s0 = results[name]
    assert abs(cov - 0.9048) < 5e-4 and abs(avg - 1.464) < 5e-4
    assert abs(s1 - 0.536) < 5e-4 and abs(s2 - 0.464) < 5e-4 and s0 == 0.0
_, _, k1_raw, k0_raw = conformal_sets(q_cal, y_cal, q_test)
_, _, k1_s, k0_s = conformal_sets(q_cal_s, y_cal, q_test_s)
assert np.array_equal(k1_raw, k1_s) and np.array_equal(k0_raw, k0_s)
print("CONFORMAL FINDING: raw and scaled sets are identical, case for case")

# --- Abstention: answer only when max prob >= tau (scaled probs) ---
conf = np.maximum(q_test_s, 1 - q_test_s); pred = np.where(q_test_s >= .5, 1, 0); correct = (pred == y_test)
print("ABSTAIN (confidence route, scaled):")
abstain = {}
for tau in [0.5, 0.6, 0.7, 0.8, 0.9]:
    m = conf >= tau
    abstain[tau] = (float(m.mean()), float(correct[m].mean()))
    print(f"  tau={tau:.1f} answered={m.mean():.4f} acc_on_answered={correct[m].mean():.4f} risk={1 - correct[m].mean():.4f}")
assert abs(abstain[0.5][0] - 1.0) < 1e-12 and abs((1 - abstain[0.5][1]) - 0.2875) < 5e-4
assert abs(abstain[0.7][0] - 0.5162) < 5e-4 and abs((1 - abstain[0.7][1]) - 0.1768) < 5e-4
assert abs(abstain[0.9][0] - 0.0945) < 5e-4 and abs((1 - abstain[0.9][1]) - 0.0794) < 5e-4

# Conformal singleton route (scaled)
thr, rank, keep1, keep0 = conformal_sets(q_cal_s, y_cal, q_test_s)
size = keep1.astype(int) + keep0.astype(int)
m = size == 1; single_pred = np.where(keep1 & m, 1, 0)
sing_acc = float((single_pred[m] == y_test[m]).mean())
print(f"ABSTAIN (singleton-set route): answered={m.mean():.4f} acc={sing_acc:.4f} empty={float((size == 0).mean()):.4f} both={float((size == 2).mean()):.4f}")
assert abs(float(m.mean()) - 0.5363) < 5e-4 and abs(sing_acc - 0.8224) < 5e-4

# Second seed robustness for conformal scaled
rng2 = np.random.default_rng(777)
_, _, yc2, qc2 = gen(2000, rng2); _, _, yt2, qt2 = gen(4000, rng2)
thr2, rank2, cov2, avg2, s1b, s2b, s0b = conformal_report(scale(qc2, Tbest), yc2, scale(qt2, Tbest), yt2)
print(f"SEED777 scaled conformal: thr={thr2:.4f} coverage={cov2:.4f} avg_size={avg2:.3f}")
assert abs(cov2 - 0.9060) < 5e-4 and abs(avg2 - 1.465) < 5e-4
print(f"Base rate test={y_test.mean():.4f} cal={y_cal.mean():.4f}")
print("ALL PACK FIGURES REPRODUCED: board check, temperature, ECE, Brier, AUC, "
      "accuracy, conformal coverage and set sizes, abstention curve, singleton route, second seed")
