# Capstone 2 Report Template - From Scratch, With Ablations

Course: Advanced Machine Learning - The Complete Course (Capstone 2)
Companion repo: https://github.com/ranadhir19/machine-learning-advanced-course

Copy this template into capstone-2/submissions/ and complete every
section. Length is not graded. Precision is. Every number in the
report must be traceable to a run you made, with its settings stated
beside it.

## 1. Artefact and source design

- The artefact chosen (Option One, Two or Three) and the source
  design it follows, cited as an idea source.
- The design's load-bearing choices, and the assumptions each one
  carries.
- Any load-bearing choice absent from your build, named here (its
  absence must then appear as one of your ablations).

## 2. Implementation

- Architecture and mechanism, stated exactly enough that another
  learner could rerun the build unaided: dimensions, parameter count
  counted by the code, training steps, seeds, and every stated
  simplification (for example, a variance told to the model rather
  than learned).
- The faithfulness position: which parts are your own code, and which
  framework arithmetic or optimiser you used, named.
- The faithfulness checks run before training - board checks and
  gradient audits - with their results.

## 3. Reference comparison

- Your full build's headline numbers beside the Coding Session's
  reference numbers for your artefact, in one table.
- Every shortfall shown, not rounded away, with your reading of what
  causes it (scale, training length, instrument).

## 4. Ablation study

One subsection per ablation (at least two):

- The component changed - exactly one.
- The prediction, reproduced verbatim as recorded before the run:
  what will change, what will not, and which measurement decides.
- The measured outcome, against the prediction.
- Your interpretation, including where the prediction was wrong.
- Any comparability caution (for example, an objective whose bound
  is not comparable across runs) carried in the text.

No ablation you ran may be dropped from this section, whatever its
result.

## 5. Limitations

- What teaching scale hides; what your measurements cannot see.
- The question your study leaves open, and the run that would answer
  it.
