# MLA 1.02 Tutorial Reference Solution - Three Broken Runs, Three Diagnoses

Course: Advanced Machine Learning - The Complete Course (MLA 1.02 Tutorial)
Companion repo: https://github.com/ranadhir19/machine-learning-advanced-course

Sealed reference solution. Do the exercise in `tutorial_exercise.md`
before opening this file. All three runs are fictional composites created
for this course; the numbers below are computed from the shipped tables
in `training_traces.csv`.

## Run One - the step was the failure

**Mechanism.** Step size beyond the stability ceiling for the steepest
curvature in the problem: geometric divergence.

**Evidence.** The loss grows at every recorded epoch, 2.10 to 13.00,
multiplying by about 1.256 at every step (ratios between 1.254 and
1.257), a total growth of 6.19 times. The gradient norm grows at the
same rate, 4.2 to 25.9. Constant-ratio growth in both signals is the
signature of the steep coordinate overshooting further at every step,
not of noise or a bad batch.

**Prescription.** Cut the step size below the ceiling - divide it by a
factor that covers the growth - then verify the loss falls monotonically
before trusting the run again.

**Refusal.** Do not change the model, the data, or the optimiser first:
each spends a day re-diagnosing a problem the trace already located in
a single number.

## Run Two - the run that never started

**Mechanism.** Dead rectified units: most of the first layer passes no
gradient, so the loss reports absent capacity, not slow learning.

**Evidence.** Over thirty epochs the loss moves from 2.310 to 2.291, a
total fall of 0.019, sitting on the ten-class chance level of about
2.303 from the start. The gradient norm sits near 0.003, tiny but not
zero - the few live paths. The deciding signal settles it: the fraction
of first-layer rectified units that never activate rises from 0.91 to
0.94.

**Prescription.** Repair the initialisation and the early updates that
killed the units - a gentler early step size, an initialisation that
keeps units alive, or an activation that cannot die outright - and
verify life directly, by the activation fraction, before watching the
loss again.

**Refusal.** Do not train longer: thirty more epochs of a 0.019 fall is
a budget spent waiting for units that cannot wake up. No optimiser
switch resurrects a unit that passes no gradient.

## Run Three - noise became the term

**Mechanism.** Gradient noise dominant at batch size eight: the iterate
wanders a noise ball instead of descending.

**Evidence.** The loss fell cleanly for ten epochs, 2.05 to 1.14, on the
same surface - so geometry is not blocking this run. Across the last
ten epochs it bounces with mean 1.047, population standard deviation
0.204, range 0.52, and a fitted trend of about minus 0.003 per epoch:
no trend. The gradient norm stays large and swings with the loss. The
deciding signal is the batch size: eight examples per step, at a step
size chosen for a batch of 256.

**Prescription.** Raise the batch size, or lower the step size, or
average the iterates - each reduces the noise term relative to the
signal.

**Refusal.** Do not read the bounce as divergence and slash the step
size to near zero: Run One grows at a constant ratio, and this run does
not grow at all. Confusing the two traces is how a healthy run gets
frozen.

## Paper-lens task

The claim to check first is the second-moment forgetting behaviour from
the Adam pair: the original method's running average of squared
gradients can forget a large gradient too quickly, so a coordinate's
step can grow when it should shrink (the condition the 2018
counterexample locates). The smallest falsifying experiment: construct
a case with a rare, large gradient on one coordinate and watch whether
the step on that coordinate behaves the way the first paper's story
says it should.

## Rubric

Correctness of reasoning 30; quality of evidence - the three signals
cited with numbers - 30; honesty - assumptions stated, underdetermined
features reported rather than papered over - 20; communication in
research format 20. Pass mark: 70 of 100 overall, with no dimension
below half its marks (see `tutorial_exercise.md` for redo routing). A
diagnosis that prescribes an intervention the trace's own numbers
contradict - training Run Two longer as the primary fix, or freezing
Run Three as divergent - fails the honesty dimension regardless of its
other marks.
