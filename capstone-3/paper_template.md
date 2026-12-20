# Capstone 3 Paper Template - A Small Original Study

Course: Advanced Machine Learning - The Complete Course (Capstone 3)
Companion repo: https://github.com/ranadhir19/machine-learning-advanced-course

Copy this template into capstone-3/submissions/ and complete every
section. Length is not graded. Precision is. Every number in the
paper must be traceable to a run in your reproducibility package,
with its settings stated beside it.

## Abstract

- The seed and its claimed key result, in one or two sentences.
- The rebuilt result, at its earned size: claimed beside rebuilt.
- The one extension attempted, its kind, and what the measurements
  said - including the half of the prediction that failed, if any
  did.

## 1. Method

- The seed's recipe, stated exactly enough to rerun unaided:
  model, dimensions, parameter count counted by the code, training
  settings, seeds, and every stated simplification.
- The reproduction protocol: what was kept identical to the seed,
  and what could not be kept identical, named.
- The extension design: its kind (new setting, new baseline, or
  omitted stress test), the one thing it changes, and the prediction
  reproduced verbatim as recorded before the run - what will
  change, what will not, and which measurement decides.

## 2. Results

- The reproduction table: claimed beside rebuilt, with the
  discrepancy log. Every discrepancy is reported here, in the
  results - not in a footnote.
- The extension results at every condition run (for example, both
  stress levels), with paired or otherwise like-for-like readings
  where the instrument offers them, and intervals where they can
  be computed.
- The robustness check, where run (for example, fresh test sets),
  with its weakest case shown, not only its mean.
- The outcome stated against the advance prediction, half by half.

## 3. Limitations

- What teaching scale hides; what your measurements cannot see.
- The conditions your study did not test (for example, one
  corruption family, one generator, one split), named as untested -
  not implied away.
- The question your study leaves open, and the run that would
  answer it.

## Reproducibility package

Attach the package described in reproducibility_checklist.md. The
paper's numbers and the package's rerun must agree; where they do
not, the difference is itself a reported discrepancy.
