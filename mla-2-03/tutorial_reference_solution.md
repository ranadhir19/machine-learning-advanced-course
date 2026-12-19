# MLA 2.03 Tutorial Reference Solution - Sealed Until Attempted

Course: Advanced Machine Learning - The Complete Course (MLA 2.03 Tutorial)
Companion repo: https://github.com/ranadhir19/machine-learning-advanced-course

Do the exercise in `tutorial_exercise.md` before opening this file.

## Reference restated

Real held-out data: shares in thirds; generating spread 0.35; mean
distance to nearest centre 0.453; mean score under the true density
-1.887 nats; low-density share about 13 percent. Coding Session
adversarial audit: shares 0.342, 0.345, 0.313; mean distance 0.363;
tightest spread 0.229; mean sample score -1.634; low-density share
7.8 percent. The grids in `sample_grids.csv` were generated from
the exercise specifications under seeds 20261216, 20261217,
20261218 and 20261219 (Grids One to Four); their nearest-centre
counts reproduce the fixed figures below exactly, and the remaining
recomputed figures sit within sampling variation of them.

## Grid One - mode collapse

Counts 306, 294, 0: the third component receives no samples at
all. The deciding measurement is the zero coverage share - a third
of everything the data can be is never generated. The misleading
measurement is variety inside the visited components, which is
honest (spreads near the generating 0.35, distances near 0.453):
a variety-first reading calls this grid healthy, and it is not.

## Grid Two - mode shrinkage

Counts 205, 207, 188 - coverage complete, shares 0.342, 0.345,
0.313. The deciding measurements are variety and the sample score:
mean distance 0.363 against real data's 0.453 (about 80 percent);
tightest spread 0.229 against the generating 0.35; samples score
-1.634 under the true density, above real data's own -1.887 -
over-concentration counted, not excellence. The misleading
measurement is coverage, the healthiest-looking shares in the set,
reinforced by the smallest low-density share (7.8 percent, 47 of
600): precision without variety.

## Grid Three - leakage

Counts 190, 205, 205 - coverage complete. The deciding measurement
is placement: low-density share 28.0 percent (168 of 600), about
2.1 times real data's rate of about 13 percent, with mean distance
0.512 above real data's 0.453, per-component spreads about 0.44
above the generating 0.35, and mean sample score -2.41, well below
real data's -1.887. The misleading measurement is coverage, again
complete: the failure is where the samples fall, not whether every
region is visited.

## Grid Four - no failure geometry (the control)

Counts 198, 204, 198; mean distance 0.449 against 0.453;
per-component spreads 0.348, 0.352, 0.355 against the generating
0.35; low-density share 13.5 percent (81 of 600) against real
data's about 13 percent; mean sample score -1.902, 0.015 from real
data's -1.887. Every measurement agrees with the reference within
the tolerance sampling at 600 draws itself sets. The misleading
move is any single row read without its tolerance; inventing a
defect here fails the exercise exactly as missing one elsewhere
does.

## Rubric

Correctness of reasoning 30; quality of evidence - the three
measurements reported in order, the deciding one cited for each
diagnosis - 30; honesty - failures named where measured, none
invented where not, Grid Two's over-concentration reported rather
than praised - 20; communication in research format 20.
Pass mark: 70 of 100 overall, with no dimension below half its
marks. A diagnosis that certifies a grid on coverage alone, reports
a failure it did not measure, or reads Grid Two's sample score as
excellence fails the honesty dimension regardless of its other
marks.
