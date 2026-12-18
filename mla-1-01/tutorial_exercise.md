# MLA 1.01 Tutorial Exercise - Three Curves, Three Diagnoses (and a Fourth That Refuses)

Course: Advanced Machine Learning - The Complete Course (MLA 1.01 Tutorial)
Companion repo: https://github.com/ranadhir19/machine-learning-advanced-course

All four curves are fictional composites created for this course. Error is
squared-error loss; each curve shows training and validation error at
training set sizes 50, 100, 200, 400, 800 for one fixed model class, plus a
capacity probe at 800 examples where the brief provides one. The full
tables are in `learning_curves.csv` beside this brief.

## The method (from the lesson)

Read each curve by three features and then the probe: the **gap** between
training and validation error, the **settled level** both curves approach,
and the **remaining slope** at the largest size. Then let the capacity
probe decide what the curve alone cannot.

## Deliverable (per curve)

1. The regime named.
2. The dominant term, evidenced by gap, settled level, remaining slope,
   and the probe where given - numbers cited, not adjectives.
3. One prescribed intervention.
4. One intervention explicitly not taken, with the reason.

For Curve Four there is no probe, deliberately. Instead of a committed
diagnosis, submit: the additional measurement you would request first,
and why the curve alone cannot settle the regime.

## Pass mark and redo routing

**Pass mark: 70 of 100 overall, with no dimension below half its marks.**
The rubric (see the reference solution) weights correctness of reasoning
30, quality of evidence 30, honesty 20, communication 20.

Redo routing, by section:

- Correctness below 15 of 30: redo the MLA 1.01 Whiteboard derivation,
  then resubmit the affected curve diagnoses only.
- Evidence below 15 of 30: redo the MLA 1.01 Coding Session sweep
  (change the seed in `capacity_sweep.py` and report which terms moved),
  then resubmit with numbers cited for every claim.
- Honesty failure (a probe result the brief did not give, or a committed
  Curve Four diagnosis without requesting the settling measurement):
  the exercise is returned unpassed regardless of other marks; redo
  Segment F of the Tutorial and resubmit Curve Four in full.
- Communication below 10 of 20: resubmit in the research format used by
  the reference solution (claim, evidence, prescription, refusal).

Do the exercise before opening `tutorial_reference_solution.md`.
