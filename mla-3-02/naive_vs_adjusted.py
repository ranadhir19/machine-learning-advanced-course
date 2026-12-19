#!/usr/bin/env python3
"""MLA 3.02 Coding Session harness: naive predictor vs adjusted estimate.

Course: Advanced Machine Learning - The Complete Course (MLA 3.02)
Companion repo: https://github.com/ranadhir19/machine-learning-advanced-course

Plain NumPy throughout; no ML library is used, so the naive and
adjusted computations can be read line by line.

Board check first: on the MLA 3.02 Whiteboard's counts (easier
coached eighteen of twenty, uncoached eighty of one hundred; harder
coached thirty of one hundred, uncoached four of twenty), the
stratum differences are plus ten and plus ten, the pooled difference
is minus thirty, and standardisation to the combined population
gives sixty against fifty percent. All four statements are asserted
exactly before any synthetic data are generated.

Instrument: an original synthetic teaching instrument, a fictional
composite created for this topic. Seed 20261217; twelve thousand
learners, six thousand per readiness group; assignment probability
one sixth (easier) and five sixths (harder); pass probability eighty
or twenty percent by group plus exactly ten points if coached, so
the ground-truth average effect is plus ten points by construction.
Measured at pack time and reproduced by this harness: pooled naive
difference minus 0.3027, stratum differences plus 0.0999 and plus
0.0908, standardised effect plus 0.0953, inverse-probability
weighting plus 0.0953, cell-mean predictor accuracy 0.7688, AUC
0.7852, Brier 0.1738; a second seed (777) gives pooled minus 0.3157
and standardised plus 0.0911. The effect is constant across groups
by construction, and the predictor audit is in-sample by design;
both limits are stated in the lesson narration.
"""
import numpy as np

rng = np.random.default_rng(20261217)

# --- Board check (exact, from Whiteboard counts) ---
# easier: coached 18/20, uncoached 80/100 ; harder: coached 30/100, uncoached 4/20
ec, eu, hc, hu = 18/20, 80/100, 30/100, 4/20
pooled_t = (18+30)/(20+100)
pooled_u = (80+4)/(100+20)
assert abs(ec-0.90) < 1e-12 and abs(hc-0.30) < 1e-12
assert abs((ec-eu)-0.10) < 1e-12 and abs((hc-hu)-0.10) < 1e-12
assert abs(pooled_t-0.40) < 1e-12 and abs(pooled_u-0.70) < 1e-12
assert abs((pooled_t-pooled_u)-(-0.30)) < 1e-12
std_t = 0.5*ec + 0.5*hc
std_u = 0.5*eu + 0.5*hu
assert abs(std_t-0.60) < 1e-12 and abs(std_u-0.50) < 1e-12
print("BOARD CHECK PASS: stratum diffs +0.10/+0.10, pooled -0.30, standardised 0.60 vs 0.50")

# --- Synthetic data ---
N_PER_STRATUM = 6000
n = 2 * N_PER_STRATUM
Z = np.array([1]*N_PER_STRATUM + [0]*N_PER_STRATUM)  # 1=easier
p_treat = np.where(Z == 1, 1/6, 5/6)
T = (rng.random(n) < p_treat).astype(int)
p_y = np.where(Z == 1, 0.80, 0.20) + 0.10 * T
Y = (rng.random(n) < p_y).astype(int)
print(f"N={n}, treated={T.sum()}, untreated={(1-T).sum()}")
print(f"treated share easier: {T[Z==1].mean():.4f} (design 0.1667), harder: {T[Z==0].mean():.4f} (design 0.8333)")

def rate(mask):
    return Y[mask].mean(), mask.sum()

# Pooled naive difference
rt, nt = rate(T == 1); ru, nu = rate(T == 0)
print(f"POOLED naive: treated {rt:.4f} (n={nt}), untreated {ru:.4f} (n={nu}), diff {rt-ru:+.4f}")

# Stratum differences
for z, name in [(1, "easier"), (0, "harder")]:
    a, na = rate((Z == z) & (T == 1)); b, nb = rate((Z == z) & (T == 0))
    se = np.sqrt(a*(1-a)/na + b*(1-b)/nb)
    print(f"STRATUM {name}: treated {a:.4f} (n={na}), untreated {b:.4f} (n={nb}), diff {a-b:+.4f} (SE {se:.4f})")

# Standardisation to combined population (weights = stratum shares in full sample)
w_e = (Z == 1).mean(); w_h = 1 - w_e
st_t = w_e * rate((Z==1)&(T==1))[0] + w_h * rate((Z==0)&(T==1))[0]
st_u = w_e * rate((Z==1)&(T==0))[0] + w_h * rate((Z==0)&(T==0))[0]
# SE for standardised diff: sum w_z^2 * var(diff_z)
se_std = 0.0
for z, w in [(1, w_e), (0, w_h)]:
    a, na = rate((Z == z) & (T == 1)); b, nb = rate((Z == z) & (T == 0))
    se_std += w**2 * (a*(1-a)/na + b*(1-b)/nb)
se_std = np.sqrt(se_std)
print(f"STANDARDISED (combined pop, weights {w_e:.3f}/{w_h:.3f}): treated {st_t:.4f}, untreated {st_u:.4f}, ATE {st_t-st_u:+.4f} (SE {se_std:.4f})")
print(f"  95% CI for ATE: [{st_t-st_u-1.96*se_std:+.4f}, {st_t-st_u+1.96*se_std:+.4f}]  (truth +0.100)")

# IPW with empirical propensities per stratum
ate_ipw_terms = np.empty(n)
for z in (1, 0):
    m = Z == z
    e = T[m].mean()
    ate_ipw_terms[m] = T[m]*Y[m]/e - (1-T[m])*Y[m]/(1-e)
ate_ipw = ate_ipw_terms.mean()
se_ipw = ate_ipw_terms.std(ddof=1)/np.sqrt(n)
print(f"IPW (empirical propensity by stratum): ATE {ate_ipw:+.4f} (SE {se_ipw:.4f})")

# Saturated linear probability model (OLS with T, Z, T*Z) via least squares
X = np.column_stack([np.ones(n), T, Z, T*Z])
beta, *_ = np.linalg.lstsq(X, Y, rcond=None)
print(f"LPM saturated: intercept {beta[0]:.4f}, T coef {beta[1]:+.4f} (harder-stratum effect), Z coef {beta[2]:+.4f}, T*Z {beta[3]:+.4f}")
print(f"  implied easier effect = T + T*Z = {beta[1]+beta[3]:+.4f}; average effect at sample mix = {beta[1]+beta[3]*Z.mean():+.4f}")

# Naive model: OLS of Y on T alone (the pooled mistake in model form)
Xn = np.column_stack([np.ones(n), T])
bn, *_ = np.linalg.lstsq(Xn, Y, rcond=None)
print(f"NAIVE LPM (Y on T only): T coef {bn[1]:+.4f}")

# Naive predictor: logistic-style scoring by observed group means (T,Z cells predict pass)
# Predictor ranking by predicted outcome vs uplift ranking
cells = {}
for z in (1, 0):
    for t in (1, 0):
        a, na = rate((Z == z) & (T == t))
        cells[(z, t)] = a
print("CELL predicted pass rates (predictor's view):")
for k in [(1,1),(1,0),(0,1),(0,0)]:
    print(f"  Z={'easier' if k[0] else 'harder'}, T={k[1]}: {cells[k]:.4f}")
print(f"UPLIFT by stratum (treated minus untreated cell): easier {cells[(1,1)]-cells[(1,0)]:+.4f}, harder {cells[(0,1)]-cells[(0,0)]:+.4f}")
print("Predictor ranks easier-untreated (0.80 design) far above harder-treated (0.30 design),")
print("yet the measured change from treatment is the same +0.10 in both strata (design truth).")

# Predictor accuracy: predict pass if cell rate > 0.5 (uses T and Z, trained on same data = in-sample, stated)
pred = np.array([cells[(z, t)] for z, t in zip(Z, T)])
acc = ((pred > 0.5).astype(int) == Y).mean()
# Brier
brier = np.mean((pred - Y)**2)
print(f"NAIVE PREDICTOR (cell-mean, in-sample): accuracy {acc:.4f}, Brier {brier:.4f}")
# AUC-ish: Mann-Whitney
from itertools import product
# fast AUC via ranks
order = np.argsort(pred); ranks = np.empty(n); ranks[order] = np.arange(1, n+1)
# handle ties by average rank
import collections
for v in np.unique(pred):
    m = pred == v
    ranks[m] = ranks[m].mean()
auc = (ranks[Y==1].sum() - Y.sum()*(Y.sum()+1)/2) / (Y.sum()*(n-Y.sum()))
print(f"NAIVE PREDICTOR AUC: {auc:.4f}")

# Errors vs truth summary
print("ERRORS vs truth (+0.100):")
print(f"  pooled naive error: {(rt-ru)-0.10:+.4f}")
print(f"  standardised error: {(st_t-st_u)-0.10:+.4f}")
print(f"  IPW error: {ate_ipw-0.10:+.4f}")

# Second seed robustness
rng2 = np.random.default_rng(777)
Z2 = Z.copy()
T2 = (rng2.random(n) < p_treat).astype(int)
Y2 = (rng2.random(n) < (np.where(Z2==1,0.80,0.20)+0.10*T2)).astype(int)
def r2(mask, Yv=Y2, Tv=T2): return Yv[mask].mean()
pool2 = r2(T2==1)-r2(T2==0)
std2 = 0.5*(r2((Z2==1)&(T2==1))-r2((Z2==1)&(T2==0))) + 0.5*(r2((Z2==0)&(T2==1))-r2((Z2==0)&(T2==0)))
print(f"SECOND SEED 777: pooled {pool2:+.4f}, standardised ATE {std2:+.4f}")
