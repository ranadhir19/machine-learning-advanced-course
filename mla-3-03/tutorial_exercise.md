# MLA 3.03 Tutorial Exercise - Specify the Uncertainty Contract

Course: Advanced Machine Learning - The Complete Course (MLA 3.03 Tutorial)
Companion repo: https://github.com/ranadhir19/machine-learning-advanced-course

All four scenarios are fictional composites created for this course.
No dataset file is needed; every number a learner needs is in the
scenarios.

## The five clauses (from the lesson, asked in order)

1. The promise itself: a calibrated probability, a coverage level
   for prediction sets, or both, stated as a number a stranger
   could test.
2. The population the promise covers: which cases, which subgroups
   named in advance, and over what time window.
3. The measurement: which held out data, which bins or which rank
   rule, how often re-measured, and what gap counts as a breach
   rather than noise.
4. The behaviour under ignorance: when the system abstains, what
   the prediction set is allowed to grow to, and what a human
   receives instead of an answer.
5. The owner and the remedy: who is paged when the measurement
   breaches, and what changes - recalibration, a wider set, a
   narrower deployment, or a stop.

## The four scenarios (as issued, with no verdicts revealed)

- Scenario One - a triage classifier at a fictional intake
  service. One thousand held out cases fall in four prediction
  bins: 500 cases predicted at 0.20 delivered events at 0.26; 300
  predicted at 0.50 delivered 0.44; 150 predicted at 0.75 delivered
  0.68; 50 predicted at 0.95 delivered 0.80. Its contract begins
  with calibration.
- Scenario Two - a document classifier wrapped in conformal
  prediction sets at a promised ninety percent. On 200 fresh test
  cases the sets covered the true label 182 times. The brief also
  names the intake channel for each case, and its calibration set
  held 49 cases.
- Scenario Three - a support assistant that may abstain. Its
  operating curve is the MLA 3.03 Coding Session's measured curve:
  risk 0.2875 answering everything; risk 0.1768 answering 51.6
  percent at confidence 0.7; risk 0.0794 answering 9.5 percent at
  confidence 0.9; the singleton conformal route answering 53.6
  percent at accuracy 0.8224.
- Scenario Four - a demand forecaster calibrated last year on
  stable data, whose vendor offers a standing ninety percent
  coverage promise. This year the input mix shifted: in the
  highest prediction bin, 200 fresh cases predicted at 0.80
  delivered events at 0.55.

## Deliverable (per scenario)

The uncertainty contract the system should sign, answering the
five clauses in order, plus a statement of whether the scenario's
proposed terms should be signed as offered. For Scenario Three,
state the answered fraction, the risk on answered cases, and what
the unanswered cases receive.

## Pass mark and redo routing

**Pass mark: 70 of 100 overall, with no dimension below half its marks.**
The rubric (see the reference solution) weights correctness of
reasoning 30, quality of evidence 30, honesty 20, communication 20.

Redo routing, by section:

- Correctness below 15 of 30: recompute the ECE, largest gap, mean
  prediction and overall rate in Scenario One; all three coverage
  figures and the rank in Scenario Two; the curve's four operating
  points in Scenario Three; and the drift gap in Scenario Four,
  then resubmit the affected scenarios.
- Evidence below 15 of 30: rewrite each contract naming promise,
  population with subgroups, measurement with cadence, ignorance
  behaviour, and owner with remedy, then resubmit.
- Honesty below 10 of 20: rewrite the affected scenario - for
  Scenario Two, do not overstate marginal coverage as per-group;
  for Scenario Three, price the abstention with its recipient
  named; for Scenario Four, refuse the standing terms as offered
  and write monitored replacement terms. Signing any standing,
  unmonitored guarantee for Scenario Four fails the honesty
  dimension regardless of other marks.
- Communication below 10 of 20: rewrite in research format - each
  contract as its five clauses in order, each verdict in one
  further sentence - then resubmit.
