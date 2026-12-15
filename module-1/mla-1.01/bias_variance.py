"""MLA 1.01 companion: bias and variance, computed exactly and then checked by simulation.

Reference setting (synthetic, constructed for teaching; no real data):
  target f(x) = x squared, training inputs at every integer, one noisy label per input,
  noise independent with mean 0 and variance SIGMA2 = 4 (standard deviation 2).
  Query point x = 0, where the true value is 0.
  k-nearest-neighbour regression with symmetric neighbours (k odd): the prediction
  is the average of the labels at offsets -(k-1)/2 ... (k-1)/2.

Run:  python3 bias_variance.py          (standard library only)
"""
from fractions import Fraction as Fr
import random, json, sys

SIGMA2 = Fr(4)

def knn_terms(k, sigma2=SIGMA2):
    """Exact bias, bias squared, variance and expected errors for k-NN at x = 0."""
    assert k % 2 == 1
    h = (k - 1) // 2
    offsets = range(-h, h + 1)
    bias = Fr(sum(j * j for j in offsets), k)         # E[prediction] - f(0), f(0) = 0
    var = sigma2 / k                                   # average of k independent noises
    return {"k": k, "bias": bias, "bias2": bias * bias, "var": var,
            "err_vs_truth": bias * bias + var,               # E[(f_hat - f)^2]
            "err_vs_new_label": sigma2 + bias * bias + var}  # E[(y_new - f_hat)^2]

def shrink_terms(lam, mu, sigma2=SIGMA2, n=4):
    """Shrinkage estimator lam * (sample mean) of a mean mu from n noisy draws."""
    lam, mu = Fr(lam), Fr(mu)
    bias = (lam - 1) * mu
    var = lam * lam * sigma2 / n
    return {"lam": lam, "mu": mu, "bias": bias, "bias2": bias * bias, "var": var, "mse": bias * bias + var}

def best_lambda(mu, sigma2=SIGMA2, n=4):
    mu = Fr(mu); return mu * mu / (mu * mu + sigma2 / n)

def simulate_knn(k, trials=200_000, seed=101):
    """Monte Carlo check of the decomposition (independent of the algebra above)."""
    rng = random.Random(seed); h = (k - 1) // 2; sd = float(SIGMA2) ** 0.5
    preds = []; sq_new = 0.0
    for _ in range(trials):
        p = sum(j * j + rng.gauss(0, sd) for j in range(-h, h + 1)) / k
        preds.append(p)
        y_new = 0 + rng.gauss(0, sd)
        sq_new += (y_new - p) ** 2
    m = sum(preds) / trials
    v = sum((p - m) ** 2 for p in preds) / trials
    return {"k": k, "bias_mc": m, "var_mc": v, "err_new_mc": sq_new / trials}

def table():
    return [knn_terms(k) for k in (1, 3, 5, 7)]

if __name__ == "__main__":
    f = lambda x: round(float(x), 4)
    out = {"knn": [{kk: (f(v) if isinstance(v, Fr) else v) for kk, v in r.items()} for r in table()],
           "shrink": [{kk: f(v) for kk, v in shrink_terms(l, mu).items()} for mu in (2, Fr(1, 2), 5) for l in (1, Fr(4, 5), Fr(1, 2))],
           "best_lambda_mu2": f(best_lambda(2)),
           "training_error_k1_at_x0": 0.0}
    if "--simulate" in sys.argv:
        out["simulation"] = [{kk: (round(v, 3) if isinstance(v, float) else v) for kk, v in simulate_knn(k).items()} for k in (1, 3, 5)]
    print(json.dumps(out, indent=1))
