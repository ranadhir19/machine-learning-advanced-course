"""MLA 1.01 companion, Part 3 (Coding Session): build the Part 1 and Part 2 numbers from scratch.

Nothing here imports bias_variance.py or bounds_nfl.py. Each number is rebuilt by brute force
(simulation, counting or search) and then compared with the closed forms from Parts 1 and 2.

Reference setting (synthetic, constructed for teaching; no real data):
  target f(x) = x squared, training inputs at the integers -10 ... 10, one noisy label per input,
  noise with mean 0 and standard deviation 2 (variance 4); query point x = 0 (true value 0).

Needs Python 3.12 or newer (random.binomialvariate arrived in 3.12).
Run:  python3 from_scratch.py                (standard library only, seeded, a few seconds on a laptop)
      python3 from_scratch.py --models 200   (practice task: change the number of candidate models)
"""
import math, random, statistics, sys, json

XS = list(range(-10, 11))
SD = 2.0

def f(x):
    return x * x

def make_training_set(rng):
    """One fresh training set: a noisy label at every integer input."""
    return [(x, f(x) + rng.gauss(0, SD)) for x in XS]

def knn_predict(data, x0, k):
    """Average the labels of the k training inputs nearest to x0 (ties broken by x)."""
    near = sorted(data, key=lambda p: (abs(p[0] - x0), p[0]))[:k]
    return sum(y for _, y in near) / k

def bias_variance_by_simulation(k, trials=20_000, seed=7):
    """Draw many training sets, refit each time, and measure bias and variance at x = 0."""
    rng = random.Random(seed)
    preds = [knn_predict(make_training_set(rng), 0, k) for _ in range(trials)]
    mean = statistics.fmean(preds)
    var = statistics.pvariance(preds, mu=mean)
    return {"k": k, "bias": mean - f(0), "variance": var, "err_vs_truth": (mean - f(0)) ** 2 + var}

def sample_size_by_search(H, delta, eps):
    """Smallest n with 2 H exp(-2 n eps^2) <= delta, found by counting up (no algebra)."""
    n = 1
    while 2 * H * math.exp(-2 * n * eps * eps) > delta:
        n += 1
    return n

def margin(H, delta, n):
    return math.sqrt(math.log(2 * H / delta) / (2 * n))

def reuse_experiment(models=50, n=2000, true_err=0.30, repeats=4000, seed=11, delta=0.05):
    """Every candidate has the same true error rate, so any gap between models is pure luck.
    Score all candidates on one held-out set, keep the best, and count how often its score
    misses its true error by more than the single-model margin and the honest (union) margin."""
    rng = random.Random(seed); fresh_rng = random.Random(seed + 1)
    m1, mH = margin(1, delta, n), margin(models, delta, n)
    miss1 = missH = 0; best_scores = []; fresh_scores = []
    for _ in range(repeats):
        scores = [rng.binomialvariate(n, true_err) / n for _ in range(models)]
        best = min(scores); best_scores.append(best)
        miss1 += abs(best - true_err) > m1
        missH += abs(best - true_err) > mH
        fresh_scores.append(fresh_rng.binomialvariate(n, true_err) / n)  # the chosen model on a fresh test set
    return {"models": models, "n": n, "single_margin": m1, "honest_margin": mH,
            "miss_rate_single_margin": miss1 / repeats, "miss_rate_honest_margin": missH / repeats,
            "average_best_score": statistics.fmean(best_scores), "average_fresh_score": statistics.fmean(fresh_scores),
            "true_error": true_err}

def nfl_by_counting():
    """Four points a, b, c, d; training sees a = 0 and b = 1. Count, for every possible guess on
    c and d, its average accuracy on c and d over all targets that agree with the training labels."""
    targets = [(a, b, c, d) for a in (0, 1) for b in (0, 1) for c in (0, 1) for d in (0, 1)]
    consistent = [t for t in targets if t[0] == 0 and t[1] == 1]
    acc = {}
    for gc in (0, 1):
        for gd in (0, 1):
            acc[f"{gc}{gd}"] = statistics.fmean(((t[2] == gc) + (t[3] == gd)) / 2 for t in consistent)
    return {"targets": len(targets), "consistent": len(consistent), "accuracy_by_guess": acc}

if __name__ == "__main__":
    models = int(sys.argv[sys.argv.index("--models") + 1]) if "--models" in sys.argv else 50
    r = lambda x: round(x, 4)
    out = {"knn": [{k: (r(v) if isinstance(v, float) else v) for k, v in bias_variance_by_simulation(k).items()} for k in (1, 3, 5, 7)],
           "closed_form_knn": {"1": [0, 4], "3": [round(2 / 3, 4), round(4 / 3, 4)], "5": [2, 0.8], "7": [4, round(4 / 7, 4)]},
           "sample_size_search": {"H1000_eps0.05": sample_size_by_search(1000, 0.05, 0.05),
                                  "H1e6_eps0.05": sample_size_by_search(10**6, 0.05, 0.05),
                                  "H1000_eps0.025": sample_size_by_search(1000, 0.05, 0.025)},
           "reuse": {k: (r(v) if isinstance(v, float) else v) for k, v in reuse_experiment(models=models).items()},
           "nfl": nfl_by_counting()}
    print(json.dumps(out, indent=1))
