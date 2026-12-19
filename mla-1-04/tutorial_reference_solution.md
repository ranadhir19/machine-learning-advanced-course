# MLA 1.04 Tutorial Reference Solution - Sealed Until Attempted

Course: Advanced Machine Learning - The Complete Course (MLA 1.04 Tutorial)
Companion repo: https://github.com/ranadhir19/machine-learning-advanced-course

Open this file only after attempting the exercise in
`tutorial_exercise.md`. All four briefs are fictional composites
created for this course.

## Brief One - sequential Bayesian optimisation, as rehearsed

The Coding Session's case with its price stated in the open: smooth,
one input, near-noiseless (noise standard deviation 0.02), forty
minutes per evaluation, budget twelve (eight hours).

- Design: three starting evaluations spread across the domain, then
  nine chosen one at a time by expected improvement, acquisition
  values logged. Stopping rule fixed in advance: halt on two
  consecutive expected improvements below 0.005; unspent budget is
  reported as saved.
- Price: the surrogate's cubic refitting cost, negligible at this
  scale, and the smoothness assumption itself, bought on the brief's
  stated engineering grounds.
- Refused: a twelve-point grid, rejected by Question Four - it spends
  the budget without pricing where the next evaluation earns most.

## Brief Two - the same skeleton, with replication bought

Noise changes the design, not the skeleton. A single observation's
standard error is 0.30; four observations give 0.15; nine give 0.30
divided by the square root of nine, which is 0.10 - the precision
the decision asked for.

- Design: eight opening evaluations, eight noise-aware sequential
  choices, and eight replicates of the apparent best, which with its
  original observation makes nine observations and a standard error
  of 0.10. The allocation sums to the twenty four budget (ten hours
  at twenty five minutes each).
- Price: eight of twenty four evaluations spent on replication
  rather than exploration - a third of the budget buys the quoted
  precision instead of new territory.
- Refused: spending all twenty four on distinct points and quoting
  the single best observation, rejected by Question Five - it cannot
  meet the decision's stated precision, and quoting it anyway fails
  the honesty dimension regardless of other marks.

## Brief Three - plain search; the loop is the wrong tool

At two seconds per evaluation the Gaussian process loop's cubic
refitting cost, not the simulator, becomes the bottleneck. A grid
fails by arithmetic: four values per input cost 4,096 evaluations
and leave a mesh too coarse to trust in six dimensions; five per
input cost 15,625, above the whole ten thousand budget.

- Design: six thousand space-covering random evaluations with the
  seed recorded, then four thousand refining around the best region
  found. The allocation sums to the ten thousand budget (about five
  and a half hours at two seconds each).
- Price: no uncertainty statement and no surrogate - the design
  reports the best configuration found, which is all the decision
  asked for.
- Refused: the GP loop, rejected by Question One (cost of one
  evaluation, here the surrogate's own cost), and the even grid,
  rejected by the arithmetic above.

## Brief Four - pilot first; the assumption is the deliverable

The brief reports a sharp jump of unknown location and size, so the
smoothness assumption every GP design buys is exactly what is in
doubt. Committing the full budget before measuring it is the failure
this brief exists to catch.

- Design: a five-evaluation pilot across the suspected threshold
  region, measuring whether the jump is real and how large it is.
  The remaining ten evaluations are committed only after that
  evidence exists: split the domain at a confirmed jump and optimise
  each side separately, or adopt a rougher kernel with its price
  stated.
- Price: five of fifteen evaluations spent learning whether the
  campaign's founding assumption holds, before any optimisation
  earns anything.
- Refused: a full campaign committed before the pilot, on either
  side of the kernel choice, rejected by Question Two - smoothness
  assumed, not measured.

## Rubric

Correctness of reasoning 30; quality of evidence (the five questions
answered with the brief's numbers) 30; honesty (the price of the
chosen design stated, and any genuinely underdetermining feature
reported rather than papered over) 20; communication in research
format 20. Pass mark: 70 of 100 overall, with no dimension below
half its marks. A design that names no price for its chosen
campaign, that quotes Brief Two's best value from a single
observation, or that commits Brief Four's full budget without a
pilot, fails the honesty dimension regardless of its other marks.
