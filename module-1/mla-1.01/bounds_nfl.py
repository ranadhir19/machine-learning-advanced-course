"""MLA 1.01 companion: what a finite-class generalisation bound promises, and the No Free Lunch count.

Hoeffding plus the union bound, for a hypothesis class H fixed BEFORE the data are seen,
losses in [0, 1], n independent samples:
  P( some h in H has |true risk - sample risk| > eps ) <= 2 |H| exp(-2 n eps^2)
Setting the right side to delta:
  n >= ln(2 |H| / delta) / (2 eps^2)        and, for a given n,
  eps = sqrt( ln(2 |H| / delta) / (2 n) )

Run:  python3 bounds_nfl.py          (standard library only)
"""
import math, itertools, json

def n_needed(H, delta, eps):
    return math.ceil(math.log(2 * H / delta) / (2 * eps * eps))

def eps_for(H, delta, n):
    return math.sqrt(math.log(2 * H / delta) / (2 * n))

def nfl_offtraining(points=("a", "b", "c", "d"), train=("a", "b"), train_labels=(0, 1)):
    """Enumerate every binary target on a 4-point input space. For each deterministic
    learner (= each fixed guess on the unseen points), average its accuracy on the
    unseen points over all targets that agree with the training labels."""
    unseen = [p for p in points if p not in train]
    targets = [dict(zip(points, labs)) for labs in itertools.product((0, 1), repeat=len(points))]
    consistent = [t for t in targets if tuple(t[p] for p in train) == tuple(train_labels)]
    learners = list(itertools.product((0, 1), repeat=len(unseen)))
    acc = {}
    for g in learners:
        s = sum(sum(t[u] == gi for u, gi in zip(unseen, g)) / len(unseen) for t in consistent)
        acc["".join(map(str, g))] = s / len(consistent)
    # the same over all 16 targets (training labels ignored)
    acc_all = {"".join(map(str, g)): sum(sum(t[u] == gi for u, gi in zip(unseen, g)) / len(unseen) for t in targets) / len(targets) for g in learners}
    smooth = [t for t in consistent if t["c"] == t["b"] and t["d"] == t["c"]]  # a structured family
    return {"n_targets": len(targets), "n_consistent": len(consistent), "acc_consistent": acc, "acc_all": acc_all,
            "smooth_family_size": len(smooth), "copy_neighbour_acc_on_smooth": 1.0 if smooth else None}

if __name__ == "__main__":
    out = {
        "n_H1000_d005_e005": n_needed(1000, 0.05, 0.05),
        "n_H1e6_d005_e005": n_needed(10**6, 0.05, 0.05),
        "n_H1000_d005_e0025": n_needed(1000, 0.05, 0.025),
        "eps_H1000_d005_n10000": round(eps_for(1000, 0.05, 10000), 4),
        "eps_H1_d005_n2000": round(eps_for(1, 0.05, 2000), 4),
        "eps_H50_d005_n2000": round(eps_for(50, 0.05, 2000), 4),
        "practice_n_H10000_d001_e005": n_needed(10000, 0.01, 0.05),
        "nfl": nfl_offtraining(),
    }
    print(json.dumps(out, indent=1))
