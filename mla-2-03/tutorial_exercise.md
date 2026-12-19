# MLA 2.03 Tutorial Exercise - Diagnose the Sample Grid: Collapse, Shrinkage, Leakage, or None

Course: Advanced Machine Learning - The Complete Course (MLA 2.03 Tutorial)
Companion repo: https://github.com/ranadhir19/machine-learning-advanced-course

All four grids are fictional composites created for this course.
Each grid holds 600 samples drawn from a model trained on the same
three-component mixture this topic has used throughout, and ships in
`sample_grids.csv` (columns: grid, component_nearest_centre, x, y).
The reference figures below are the only performance evidence given.

## Reference (real held-out data, same instrument)

Three Gaussian components, equal weights, centres (-1.2, -0.4),
(1.1, -0.6) and (0.0, 1.3), generating per-component spread 0.35.
Real held-out data: shares in thirds by construction; mean distance
to nearest centre 0.453; mean score under the true density -1.887
nats per point; low-density share (true log density below -3) about
13 percent (13.3 percent on the Coding Session harness's held-out
draw, seed 777).

## The three questions (from the lesson, asked in order)

1. Coverage: assign every sample to its nearest component and count
   the shares. A component near zero is a region the model does not
   visit at all.
2. Variety: inside each visited component, measure the spread and
   the average distance to the nearest centre, against the
   generating spread 0.35 and the real average distance 0.453.
3. Placement: score the samples under the true density; count the
   low-density share and compare the mean sample score with real
   data's -1.887.

## The four grids (fixed figures from the lesson)

- Grid One: counts 306, 294, 0. Within the two visited components,
  spreads and distances match the generating values.
- Grid Two (the Coding Session's adversarial grid): counts 205, 207,
  188; mean distance 0.363 against real data's 0.453; tightest
  per-component spread 0.229 against the generating 0.35; mean
  sample score -1.634, above real data's -1.887; low-density share
  7.8 percent (47 of 600).
- Grid Three: counts 190, 205, 205; mean distance 0.512;
  per-component spreads about 0.44; low-density share 28.0 percent
  (168 of 600), about 2.1 times real data's rate; mean sample score
  -2.41.
- Grid Four: counts 198, 204, 198; mean distance 0.449;
  per-component spreads 0.348, 0.352, 0.355; low-density share 13.5
  percent (81 of 600); mean sample score -1.902, 0.015 from real
  data's -1.887.

The coordinates in `sample_grids.csv` are generated from these
specifications under stated seeds (20261216 to 20261219, one per
grid, in the file's generating script record in the reference
solution); recomputing the measurements from the file reproduces
the counts exactly and the remaining figures within sampling
variation.

## Deliverable (per grid)

1. The three measurements, reported in the method's order: coverage
   shares; per-component spreads and mean distance; low-density
   share and mean sample score.
2. The named failure geometry - collapse, shrinkage, leakage, or
   none - with the measurement that decides it.
3. One measurement that would have misled you had you stopped there.

Plus, for Grid Four: the tolerances applied, stated as the method's
tolerances (sampling variation at 600 draws), not invented
thresholds.

## Pass mark and redo routing

**Pass mark: 70 of 100 overall, with no dimension below half its marks.**
The rubric (see the reference solution) weights correctness of
reasoning 30, quality of evidence 30, honesty 20, communication 20.

Redo routing, by section:

- Correctness below 15 of 30: redo the MLA 2.03 Whiteboard forward
  process and the board check in `gan_and_diffusion.py`, then
  resubmit the affected grids.
- Evidence below 15 of 30: re-derive every quoted figure from the
  Coding Session's printed tables (coverage shares, distances 0.453
  and 0.363, spreads 0.35 and 0.229, scores -1.887 and -1.634,
  low-density shares 7.8, 28.0 and 13.5 percent) and cite the
  figure behind each diagnosis, then resubmit.
- Honesty below 10 of 20: rewrite the affected grid naming the
  failure where measured and none where not. Certifying a grid on
  coverage alone, reporting a failure that was not measured, or
  reading Grid Two's sample score as excellence fails the honesty
  dimension regardless of other marks.
- Communication below 10 of 20: rewrite in research format -
  measurements in order, deciding measurement, misleading
  measurement - one short section per grid, then resubmit.
