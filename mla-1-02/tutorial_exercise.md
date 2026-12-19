# MLA 1.02 Tutorial Exercise - Three Broken Runs, Three Diagnoses

Course: Advanced Machine Learning - The Complete Course (MLA 1.02 Tutorial)
Companion repo: https://github.com/ranadhir19/machine-learning-advanced-course

All three runs are fictional composites created for this course. You receive
the traces as data tables in `training_traces.csv` beside this brief, without
the diagnoses, plus the settings notes below. The traces are the only run
evidence given.

## Settings sheets

- **Run One:** plain stochastic gradient descent, fixed step size,
  architecture unchanged throughout. Recorded per epoch, epochs 0 to 8:
  loss and gradient norm.
- **Run Two:** ten-class classification, cross-entropy loss (the chance
  level is the natural logarithm of ten, about 2.303). Recorded every five
  epochs, epochs 0 to 30: loss, gradient norm (about 0.003 throughout), and
  the fraction of first-layer rectified units that never activate on any
  training example (0.91 at epoch 0, rising to 0.94 at epoch 30).
- **Run Three:** recorded per epoch, epochs 1 to 20: loss; gradient norm
  large and swinging with the loss through the second half. Deciding
  signal: batch size eight, at a step size selected for a batch of 256.

## The method (from the lesson)

Read the three signals together, in order, before naming any mechanism:
the **loss shape** for the family of failure, the **gradient norm** for
its location, and the **deciding signal** chosen because the first two
cannot separate the remaining candidates. When a trace underdetermines
its diagnosis, name the measurement that would settle it rather than
committing to the fashionable mechanism.

## Deliverable (per run)

1. The mechanism named.
2. The evidence: loss shape, gradient norm, and the deciding signal,
   cited with numbers, not adjectives.
3. One prescribed intervention.
4. One intervention explicitly not taken, with the reason.

Plus the paper-lens task: state the claim from the Adam pair (Kingma and
Ba, 2015; Reddi, Kale and Kumar, 2018) you would check first, and sketch
the smallest experiment that could falsify it. Both papers are cited as
sources of ideas only; nothing from either paper is reproduced here.

## Pass mark and redo routing

**Pass mark: 70 of 100 overall, with no dimension below half its marks.**
The rubric (see the reference solution) weights correctness of reasoning
30, quality of evidence 30, honesty 20, communication 20.

Redo routing, by section:

- Correctness below 15 of 30: redo the MLA 1.02 Whiteboard valley
  derivation, then resubmit the affected run diagnoses only.
- Evidence below 15 of 30: redo the MLA 1.02 Coding Session harness
  (change the condition number in `optimiser_trajectories.py` and report
  how each method's step count moved), then resubmit with numbers cited
  for every claim.
- Honesty failure (training Run Two longer as the primary fix, or
  freezing Run Three as divergent): the exercise is returned unpassed
  regardless of other marks; redo Segments D and E of the Tutorial and
  resubmit those runs in full.
- Communication below 10 of 20: resubmit in the research format used by
  the reference solution (mechanism, evidence, prescription, refusal).

Do the exercise before opening `tutorial_reference_solution.md`.
