# Capstone 2 Rubric - From Scratch, With Ablations

Course: Advanced Machine Learning - The Complete Course (Capstone 2)
Companion repo: https://github.com/ranadhir19/machine-learning-advanced-course

The capstone is graded on faithfulness, ablation design and
interpretation, under the course framework.

## Weights

- Correctness of reasoning and implementation: 30 of 100.
- Quality of evidence: 30 of 100.
- Honesty: 20 of 100.
- Communication in research format: 20 of 100.

**Pass mark: 70 of 100 overall, with no dimension below half its marks.**

## What each dimension looks for

- Correctness: the mechanism is the learner's own code and does what
  the source design specifies; the faithfulness checks (board checks,
  gradient audits) were run before training and pass; the reference
  comparison uses the course's common footing (a bound is never
  quoted as a likelihood).
- Evidence: the full build is measured against its reference before
  any ablation begins; each ablation changes exactly one component;
  each prediction was recorded before its run and is reproduced
  verbatim; at least three measurements decide each ablation where
  the instrument offers them.
- Honesty: every reported number was obtained; every known
  discrepancy is shown, including shortfalls against the reference
  and ablations whose results cut against the design; comparability
  cautions are carried, not buried.
- Communication: the five-section research format of the report
  template; settings stated beside numbers; predictions, outcomes
  and interpretations kept distinct.

## Overriding failures

Regardless of other marks, the capstone fails on the honesty
dimension if:

- a reported number was not obtained, or
- a known discrepancy is omitted - including an ablation that was
  run and then dropped from the report because its result
  embarrassed the design.

An ablation that refutes the learner's prediction, reported and
interpreted, is a finding and does not fail.

## Redo routing

- Correctness below 15 of 30: rebuild the mechanism, rerun the
  faithfulness checks, and resubmit sections 2 and 3.
- Evidence below 15 of 30: measure the full build against its
  reference first, then rerun the ablations one component at a time
  with predictions recorded in advance, and resubmit section 4.
- Honesty below 10 of 20: restore every omitted discrepancy and every
  dropped ablation, with its measured outcome, and resubmit. An
  overriding failure is cured only by a full resubmission in which
  every number is traceable to a run.
- Communication below 10 of 20: rewrite in the five-section research
  format, one section at a time, and resubmit.
