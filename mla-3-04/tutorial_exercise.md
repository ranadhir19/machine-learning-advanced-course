# MLA 3.04 Tutorial Exercise - Dissect an Assigned Paper

Course: Advanced Machine Learning - The Complete Course (MLA 3.04 Tutorial)
Companion repo: https://github.com/ranadhir19/machine-learning-advanced-course

The assigned paper below is a fictional composite created for this
course, distinct from the topic's teaching paper in the earlier
parts. No dataset file is needed; every number a learner needs is
in the dossier.

## The five boxes (from the lesson, worked in order)

1. Claim: the claim shrunk to its tested form - task, data,
   baseline, budget and metric, with every word the headline adds
   beyond the exhibits struck through.
2. Mechanism: the story of why the method should work, split into
   as many separate stories as the method actually tells, each
   with the observation that would embarrass it.
3. Evidence: each exhibit mapped to the box it supports, and the
   headline number priced with the right arithmetic.
4. Ablation: one component removed at a time, and the ladder
   checked for whether it adds up.
5. Gap: only gaps that are testable, ranked by one question - if
   this gap closed, how much would what you believe change.

Two exercise rules bind throughout. First, every number you quote
must be one you computed from the dossier, not one the dossier
computed for you. Second, the dissection is graded on the course
framework, and its named honesty failure - reporting a conclusion
the exhibits do not carry - ends the exercise.

## The assigned-paper dossier (as issued, with no verdicts revealed)

- Method of two components: X, a confidence penalty, and Y, a
  curriculum reweighting.
- 600 test cases. Baseline 492 correct; method 528 correct.
- Tuning budgets: 5 configurations tried for the baseline, 60 for
  the method.
- Paired counts: 480 cases both models get right, 60 both get
  wrong, 48 the method alone gets right, 12 the baseline alone.
- Subgroup split: easy 400 cases (baseline 360, method 372); hard
  200 cases (baseline 132, method 156).
- Ablation: full method 528; minus X 510; minus Y 522; X alone
  498; Y alone 505.
- Three training seeds for the method score 528, 524 and 531.
- No calibration or confident-error exhibit anywhere in the
  dossier. No second split.

## Deliverable

A completed five-box dissection (claim in tested form; mechanism
stories separated, each with its embarrassing observation; evidence
mapped exhibit by exhibit with the paired pricing; ablation read
with its additivity check; gaps ranked by belief-change), the
single number you would rebuild first with the result that would
change your mind, and a Capstone 3 study sketch grown from the
strongest gap (question, prediction recorded in advance, smallest
settling experiment, reproducibility package contents).

## Pass mark and redo routing

**Pass mark: 70 of 100 overall, with no dimension below half its marks.**
The rubric (see the reference solution) weights correctness of
reasoning 30, quality of evidence 30, honesty 20, communication 20.

Redo routing, by section:

- Correctness below 15 of 30: recompute the paired gain, its
  standard error and interval from the discordant cases; the
  subgroup gains; and the ablation removal costs, individual gains
  and interaction, then resubmit the affected boxes.
- Evidence below 15 of 30: rewrite the evidence box mapping each
  exhibit to the one sentence it supports, with its qualifier, and
  the gap box ranking all four gaps by belief-change, then
  resubmit.
- Honesty below 10 of 20: rewrite the affected box - quoting the
  six-point gain without its tuning asymmetry, crediting each
  component separately from a ladder whose interaction is 17
  cases, or ranking gaps by ease while calling it belief-change
  each fails the honesty dimension regardless of other marks, as
  does a Capstone 3 sketch with no prediction recorded in advance.
- Communication below 10 of 20: rewrite in research format - the
  five boxes in order, each verdict in one further sentence - then
  resubmit.
