# Capstone 1 Brief - Reproduce and Extend

Course: Advanced Machine Learning - The Complete Course (Capstone 1,
closing Module 1)
Companion repo: https://github.com/ranadhir19/machine-learning-advanced-course

Module 1's lessons each ended in an exercise you could check. This
capstone is the module's first assessed study: take one classic
result from the shortlist below - each one a headline claim already
measured by a Module 1 Coding Session harness in this repository -
reproduce its central claim by running that harness exactly as
shipped, log every discrepancy honestly, then vary exactly one
assumption from the stated menu, with your prediction recorded
before the run, and report what changes in a short research-style
report. A claim is read to be tested, not admired.

## The shortlist (choose one)

- Claim One - capacity and the decomposition (MLA 1.01, harness
  mla-1-01/capacity_sweep.py). Known cubic truth (0.8 plus 1.2x
  minus 2x squared plus 0.7x cubed), inputs uniform on minus one
  to one, noise standard deviation 0.25, samples of 40, 400
  resamples, fixed 41-point grid, seed 20261213, degrees 1, 2, 3,
  4, 6, 9. Headlines: squared bias 0.408 at degree one and
  effectively zero at degree three; total error (squared bias plus
  variance plus noise variance 0.0625) smallest at degree three,
  0.071; variance 4.439 at degree nine, concentrated at the edges.
  Tolerance: agreement to three decimals on squared bias and
  totals at degrees one to six; degree nine's variance is compared
  as an order and a location (edge concentration), not a point
  value - the source lesson itself records its seed sensitivity
  (1.16 under seed 7).
- Claim Two - four optimisers on one quadratic (MLA 1.02, harness
  mla-1-02/optimiser_trajectories.py). Curvatures one and ten,
  condition number ten, start ten and two, exact gradients, no
  noise. Headlines: steps to first reach a loss below 0.01 are
  27 for gradient descent at step 0.15, 11 for tuned heavy-ball
  momentum, 57 for Adam at step 0.5, and 7 iterations (8 function
  evaluations) for L-BFGS-B. Tolerance: exact step counts under
  the shipped settings; any implementation difference that moves
  a count is a discrepancy-log entry, not a rounding matter.
- Claim Three - the mean-field price (MLA 1.03, harness
  mla-1-03/exact_vs_variational.py). Bayesian linear regression,
  20 inputs on the uncentred grid zero to two, generating
  intercept minus 0.3 and slope 0.8, noise standard deviation
  0.5, seed 20261214. Headlines: mean-field bound minus 16.828
  against exact log evidence minus 16.200 (gap 0.628, equal to
  the directly computed divergence to the exact posterior); each
  variational marginal variance about 28 percent of exact.
  Tolerance: agreement to three decimals on the bound, the
  evidence and the gap.

The grade does not depend on which claim you choose. It depends on
how faithfully you check it.

## Step one: reproduce before you extend

Run the shipped harness exactly as specified: the same seed, the
same sample sizes, the same grids, no silent improvements. Compare
every headline number in your claim against the number your run
produces, and write both down, side by side. Where they agree
within the tolerance above, say so and show the difference. Where
they do not agree, that is not a failure of your capstone; it is
its most valuable content, provided you log it. The discrepancy
log is a required section of the report: each mismatch, its size,
the checks you ran to locate it, and your best explanation,
including the explanation that you could not locate it.

## Step two: vary one assumption, and only one

From your claim's menu, choose exactly one variation, in advance:

- Claim One: noise standard deviation (0.125 or 0.50), or sample
  size (160).
- Claim Two: condition number (curvatures one and one hundred),
  or starting point.
- Claim Three: input grid (centred), or prior variance (four per
  weight).

State, before you run anything, what you predict will change,
what you predict will not, and why. Then change that one thing,
rerun the identical harness, and report the measured result
against your prediction. Changing two things at once, or choosing
the variation after seeing which one looks interesting, converts
a study into a story. Both are forbidden here, and the rubric
prices them.

The companion Walkthrough video works Claim One end to end in the
open, including its extension (noise standard deviation doubled
from 0.25 to 0.50, everything else fixed), so watch it before you
finalise your own extension design.

## The deliverable

A research-style report with five sections, following
report_template.md: claim, method, evidence, discrepancy log, and
extension. Submit it as an entry under capstone-1/submissions/.
Length is not graded. Precision is.

## Grading and the pass mark

**Pass mark: 70 of 100 overall, with no dimension below half its marks.**
The rubric is in rubric.md: correctness of reasoning and
implementation 30 percent; quality of evidence 30 percent;
honesty 20 percent; communication in research format 20 percent.

Two failures override the arithmetic. Reporting a reproduced
number you did not obtain fails the capstone on the honesty
dimension regardless of other marks. So does omitting a known
discrepancy. A claim that fails to reproduce, or an extension
prediction that misses, reported honestly, is a finding and does
not fail.
