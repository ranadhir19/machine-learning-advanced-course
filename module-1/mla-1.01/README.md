# MLA 1.01 — Statistical learning theory

Companion material for **Advanced Machine Learning — The Complete Course**, topic 1.01: bias and variance as a decomposition, capacity, generalisation bounds, and what no free lunch actually forbids.

Four parts, as every topic in this course:

| Part | Video | What it uses here |
|---|---|---|
| 1 | Learning Session — Bias and Variance, Taken Apart | `bias_variance.py` (k-NN table, shrinkage table, `--simulate` check) |
| 2 | Whiteboard — What a Bound Promises, and What No Free Lunch Forbids | `bounds_nfl.py` (sample sizes, epsilon, the four-point count) |
| 3 | Coding Session — Building the Numbers from Scratch | `from_scratch.py` (re-simulates the k-NN table, finds the sample sizes by counting, runs the reused-test-set experiment, counts No Free Lunch; `--models 200` for the practice task) |
| 4 | Tutorial + exercise | `exercise.md` (marked out of 100, pass mark 70) |

## The reference setting (synthetic)

Every number in Parts 1 and 2 comes from a constructed teaching example, not from real data:

- target f(x) = x², training inputs at every integer, one noisy label per input, noise with mean 0 and variance 4 (standard deviation 2);
- query point x = 0 (true value 0); k-nearest-neighbour regression with symmetric neighbours (k odd);
- shrinkage example: estimate a mean μ from n = 4 draws with noise variance 4, using λ times the sample mean.

## Run

```
python3 bias_variance.py            # exact table (fractions, printed to 4 places)
python3 bias_variance.py --simulate # adds a seeded 200,000-trial Monte Carlo check
python3 bounds_nfl.py               # bound arithmetic and the No Free Lunch enumeration
python3 from_scratch.py             # Part 3: every number rebuilt by simulation, counting or search
python3 from_scratch.py --models 200  # Part 3 practice task
python3 validate.py                 # must print VALIDATE: PASS and exit 0
```

Standard-library Python 3 only (from_scratch.py needs Python 3.12 or newer for random.binomialvariate; it runs in a few seconds). No paid tier, account or GPU is needed.

## Key numbers (k-NN at x = 0, noise variance 4)

| k | bias | bias² | variance | E[(f̂ − f)²] | E[(y_new − f̂)²] |
|---|---|---|---|---|---|
| 1 | 0 | 0 | 4 | 4 | 8 |
| 3 | 2/3 | 4/9 ≈ 0.444 | 4/3 ≈ 1.333 | 16/9 ≈ 1.778 | ≈ 5.778 |
| 5 | 2 | 4 | 0.8 | 4.8 | 8.8 |
| 7 | 4 | 16 | 4/7 ≈ 0.571 | ≈ 16.571 | ≈ 20.571 |

The decomposition used is the squared-loss one: E[(y − f̂)²] = σ² + bias² + variance. It does not carry over additively to 0-1 loss.

## Bound arithmetic (finite class fixed before the data, losses in [0, 1])

n ≥ ln(2|H|/δ) / (2ε²). With δ = 0.05, ε = 0.05: |H| = 1,000 needs 2,120 samples; |H| = 1,000,000 needs 3,501; halving ε to 0.025 at |H| = 1,000 needs 8,478.
