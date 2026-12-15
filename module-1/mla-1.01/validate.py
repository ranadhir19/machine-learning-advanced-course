"""Validate MLA 1.01 companion material. Run: python3 validate.py  (exits 0 and prints VALIDATE: PASS)"""
import json, os, subprocess, sys
from fractions import Fraction as Fr
here = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, here)
import bias_variance as bv, bounds_nfl as bn
fails = []
def chk(name, ok):
    print(("PASS " if ok else "FAIL ") + name)
    if not ok: fails.append(name)
t = {r["k"]: r for r in bv.table()}
chk("k=1: bias 0, var 4, err 4 / 8", t[1]["bias"] == 0 and t[1]["var"] == 4 and t[1]["err_vs_truth"] == 4 and t[1]["err_vs_new_label"] == 8)
chk("k=3: bias 2/3, bias2 4/9, var 4/3, err 16/9", t[3]["bias"] == Fr(2, 3) and t[3]["bias2"] == Fr(4, 9) and t[3]["var"] == Fr(4, 3) and t[3]["err_vs_truth"] == Fr(16, 9))
chk("k=5: bias 2, bias2 4, var 4/5, err 24/5 / 44/5", t[5]["bias"] == 2 and t[5]["var"] == Fr(4, 5) and t[5]["err_vs_truth"] == Fr(24, 5) and t[5]["err_vs_new_label"] == Fr(44, 5))
chk("k=7: bias 4, bias2 16, var 4/7", t[7]["bias"] == 4 and t[7]["bias2"] == 16 and t[7]["var"] == Fr(4, 7))
chk("k=3 is the best of 1,3,5,7", min(t, key=lambda k: t[k]["err_vs_truth"]) == 3)
s = bv.shrink_terms(Fr(4, 5), 2)
chk("shrinkage mu=2: lambda 0.8 -> bias2 0.16, var 0.64, mse 0.8; unbiased mse 1", s["bias2"] == Fr(4, 25) and s["var"] == Fr(16, 25) and s["mse"] == Fr(4, 5) and bv.shrink_terms(1, 2)["mse"] == 1)
chk("best lambda for mu=2 is 4/5", bv.best_lambda(2) == Fr(4, 5))
chk("shrinkage mu=5: lambda 0.8 mse 1.64 (worse than 1)", bv.shrink_terms(Fr(4, 5), 5)["mse"] == Fr(41, 25))
sim = {r["k"]: r for r in (bv.simulate_knn(k, trials=60_000) for k in (1, 3, 5))}
chk("Monte Carlo agrees with algebra (k=1,3,5, within 3%)", all(abs(sim[k]["var_mc"] - float(t[k]["var"])) / float(t[k]["var"]) < 0.03 and abs(sim[k]["err_new_mc"] - float(t[k]["err_vs_new_label"])) / float(t[k]["err_vs_new_label"]) < 0.03 for k in (1, 3, 5)))
chk("bounds: 2120 / 3501 / 8478", (bn.n_needed(1000, .05, .05), bn.n_needed(10**6, .05, .05), bn.n_needed(1000, .05, .025)) == (2120, 3501, 8478))
chk("bounds: eps 0.0230 (H=1000, n=10000)", round(bn.eps_for(1000, .05, 10000), 4) == 0.0230)
chk("reused test set: eps 0.0304 -> 0.0436 (H 1 -> 50, n 2000)", round(bn.eps_for(1, .05, 2000), 4) == 0.0304 and round(bn.eps_for(50, .05, 2000), 4) == 0.0436)
chk("Part 2 practice: 2902", bn.n_needed(10000, .01, .05) == 2902)
chk("exercise Task 3: 3095", bn.n_needed(500, .05, .04) == 3095)
k9 = bv.knn_terms(9); chk("exercise Task 1: k=9 bias 60/9, var 4/9", k9["bias"] == Fr(60, 9) and k9["var"] == Fr(4, 9))
best = lambda s2: min((1, 3, 5, 7), key=lambda k: bv.knn_terms(k, Fr(s2))["err_vs_truth"])
chk("exercise Task 2: best k 3 (noise 9), 5 (noise 36)", best(9) == 3 and best(36) == 5)
n = bn.nfl_offtraining()
chk("NFL: 16 targets, 4 consistent, every learner 0.5 off-training", n["n_targets"] == 16 and n["n_consistent"] == 4 and set(n["acc_consistent"].values()) == {0.5} and set(n["acc_all"].values()) == {0.5})
import from_scratch as fs
kn = {r["k"]: r for r in (fs.bias_variance_by_simulation(k) for k in (1, 3, 5, 7))}
chk("Part 3 from scratch: simulated k-NN bias/variance within 3% of the closed forms (k=3, 5, 7; k=1 bias ~0)", abs(kn[1]["bias"]) < 0.05 and all(abs(kn[k]["bias"] - float(t[k]["bias"])) / float(t[k]["bias"]) < 0.03 and abs(kn[k]["variance"] - float(t[k]["var"])) / float(t[k]["var"]) < 0.03 for k in (3, 5, 7)) and abs(kn[1]["variance"] - 4) / 4 < 0.03)
chk("Part 3 from scratch: counting search gives 2120 / 3501 / 8478", (fs.sample_size_by_search(1000, .05, .05), fs.sample_size_by_search(10**6, .05, .05), fs.sample_size_by_search(1000, .05, .025)) == (2120, 3501, 8478))
ru = fs.reuse_experiment()
chk("Part 3 from scratch: best of 50 misses the single-model margin more often than delta, honest margin holds", ru["miss_rate_single_margin"] > 0.05 and ru["miss_rate_honest_margin"] <= 0.05 and ru["average_best_score"] < 0.29 and abs(ru["average_fresh_score"] - 0.30) < 0.002)
nf = fs.nfl_by_counting()
chk("Part 3 from scratch: NFL count 16 / 4 / every guess 0.5", nf["targets"] == 16 and nf["consistent"] == 4 and set(nf["accuracy_by_guess"].values()) == {0.5})
ex = open(os.path.join(here, "exercise.md")).read()
chk("exercise: pass mark 70/100 and redo routing to Parts 1 and 2", "**Pass mark: 70 out of 100.**" in ex and "Part 1 (Learning Session)" in ex and "Part 2 (Whiteboard)" in ex)
print("VALIDATE: " + ("PASS" if not fails else "FAIL " + "; ".join(fails)))
sys.exit(0 if not fails else 1)
