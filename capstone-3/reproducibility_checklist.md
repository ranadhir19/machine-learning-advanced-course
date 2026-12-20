# Capstone 3 Reproducibility Checklist - The Package

Course: Advanced Machine Learning - The Complete Course (Capstone 3)
Companion repo: https://github.com/ranadhir19/machine-learning-advanced-course

The package is a first-class deliverable, graded as part of the
evidence. A package that does not rerun to the reported numbers
fails the capstone on the honesty dimension, however strong the
write-up reads. Check every item before submitting.

## Code

- [ ] The code that produced every reported number is included -
      the reproduction runs and the extension runs, not only the
      final configuration.
- [ ] One stated entry point reruns the whole study end to end.
- [ ] No reported number depends on a step performed by hand
      outside the code.

## Seeds

- [ ] Every seed is recorded: training, data generation and
      splitting, and any noise or corruption draws (in the
      Walkthrough study these are the training and data seeds of
      the MLA 3.04 harness and the noise seed 4242).
- [ ] Seeds appear in the code as named values, not only in the
      write-up.

## Environment

- [ ] Language and library versions are recorded (for example,
      Python and NumPy versions).
- [ ] The hardware class the runs were made on is recorded.
- [ ] Any version-sensitive behaviour the study relies on is
      named.

## Data provenance

- [ ] The data source is stated: origin, and licence where the
      data is not your own.
- [ ] For synthetic data, the full generation recipe is stated:
      the generator, its parameters, and its seeds - enough for a
      stranger to regenerate the same data.
- [ ] Splits are stated with their sizes and their seeds, and any
      property of the split the study's reading depends on (for
      example, whether test cases can neighbour training cases)
      is named.

## The stranger's rerun

- [ ] A reader with only this package can rerun the study and land
      on the reported numbers (in the Walkthrough study: 394, 402,
      358 and 372 at the stated checkpoints), or the difference is
      itself reported as a discrepancy in the write-up.
- [ ] Settings are stated beside numbers throughout the write-up;
      no number stands without the measurement - and the package -
      that earned it.
