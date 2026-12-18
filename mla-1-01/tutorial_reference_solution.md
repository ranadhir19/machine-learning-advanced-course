# MLA 1.01 Tutorial - Reference Solution (sealed until you have attempted the exercise)

Course: Advanced Machine Learning - The Complete Course (MLA 1.01 Tutorial)
Companion repo: https://github.com/ranadhir19/machine-learning-advanced-course

## Reference diagnoses

- **Curve One - bias-dominated.** Final gap 0.010; validation change from
  400 to 800 examples only 0.005 (settled, flat slope); the capacity probe
  cuts validation error from 0.40 to 0.18, a 55 percent reduction, so the
  shared plateau was squared bias, not noise. Prescription: enrich the
  class or engineer features that express the missing structure. Not
  taken: more of the same data (the slope is flat) and regularisation
  (it pushes against the term that is not the bill).
- **Curve Two - variance-dominated.** Training error near 0.05 at every
  size; validation falls 0.38 to 0.19 and is still falling (0.03 over the
  last doubling); final gap 0.140; the probe's richer class lowers
  training error and widens the gap. Prescription: more data first, then
  regularisation, a smaller class, or averaging across resamples.
  Not taken: enriching the class - it spends variance buying bias
  reduction this problem does not need.
- **Curve Three - the irreducible-noise floor.** Final gap 0.008;
  settled plateau near 0.15-0.16 with a flat slope; the probe reaches
  only 0.155, a gain of 0.003, inside measurement noise. Neither lever
  moves the level because the remaining term is noise. Prescription:
  audit labels and the measurement process, consider richer inputs,
  otherwise report the floor honestly and stop. Not taken: either
  modelling lever.
- **Curve Four - no committed diagnosis earns full marks.** Final gap
  0.080 with both curves still falling; the table is genuinely
  compatible with more than one regime. The settling measurement to
  request first is the capacity probe at 800 examples (a label-noise
  estimate is an acceptable second). A committed diagnosis without that
  measurement is the exercise's named failure mode: confident
  substitution.

## Rubric (planning framework applied to this exercise)

Correctness of reasoning 30 percent; quality of evidence (features and
probe cited with numbers) 30 percent; honesty (assumptions stated,
Curve Four's uncertainty reported rather than papered over) 20 percent;
communication in research format 20 percent.

**Pass mark: 70 of 100, no dimension below half its marks.** An honesty
failure - reporting a probe result the brief did not give, or committing
on Curve Four without requesting the settling measurement - fails the
exercise regardless of other marks. Redo routing is stated in
`tutorial_exercise.md`.
