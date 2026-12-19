# MLA 3.03 Tutorial Reference Solution - Sealed Until Attempted

Course: Advanced Machine Learning - The Complete Course (MLA 3.03 Tutorial)
Companion repo: https://github.com/ranadhir19/machine-learning-advanced-course

Do the exercise in `tutorial_exercise.md` before opening this file.

## Scenario One - the triage bins: cap the largest gap, not only the average

Bins (500 cases, predicted 0.20, observed 0.26), (300, 0.50, 0.44),
(150, 0.75, 0.68), (50, 0.95, 0.80). Expected calibration error
0.066; largest gap 0.15 in the top bin; mean prediction 0.41
against overall rate 0.404 - nearly equal, so an average check
passes while every bin is wrong and the top bin is wrong by
fifteen points. The contract names the bins in advance, caps the
largest bin gap as well as the average error (ECE 0.066), and sets
its re-measurement cadence, because the failure lives in a bin an
average cannot see.

## Scenario Two - coverage that splits by channel: marginal is not per group

Promised ninety percent; measured 182 of 200 (91 percent)
overall, 114 of 120 (95 percent) in channel A, 68 of 80 (85
percent) in channel B. The conformal guarantee is marginal: it
averages over the population it was calibrated on and says
nothing about any subgroup inside it. The contract keeps the
marginal promise, adds a per-group floor with a minimum group
size, and writes the remedy in advance: recalibrate within the
group, widen that group's sets, or stop claiming the coverage
there. For scale, the brief's 49-case calibration set prices a
ninety percent set at the 45th smallest score (rank 45 of 49),
which is why small calibration sets buy coarse promises.

## Scenario Three - pricing the silence: the contract names the buyer

The contract selects its operating point from the Coding
Session's measured curve: risk 0.2875 answering everything;
0.1768 at confidence 0.7 answering 51.6 percent; 0.0794 at
confidence 0.9 answering 9.5 percent; singleton conformal sets
answering 53.6 percent at accuracy 0.8224. It states the answered
fraction, the risk on answered cases, and what the unanswered
cases receive - a human queue with a stated wait, not a silent
drop. Quoting the 9.5 percent answered fraction beside the
0.0794 risk without the hand-off term fails: every point of risk
reduction on this curve was bought with cases handed to someone
else, and the contract names the buyer.

## Scenario Four - the standing promise: REFUSED as offered

REFUSED as offered. Top bin predicted 0.80 against 0.55
delivered on 200 fresh cases (gap 0.25) after an input-mix shift
voids the exchangeability the standing promise rested on. A
standing promise measured once, on last year's mix, is a promise
about a population that no longer arrives. The signed replacement
is conditional: coverage re-measured on a stated cadence against
fresh labelled cases, a drift monitor with a named threshold,
automatic widening or abstention when the monitor fires, and a
named owner for the re-measurement. A contract that cannot detect
its own breach is unmonitored, not conservative.

## Paper lens (Module 3)

The conformal framework of Vovk, Gammerman and Shafer, and the
modern practitioner introduction by Angelopoulos and Bates, are
cited as idea sources only; no text, figure or exposition is
reproduced. The claim to check first: whether a marginal coverage
guarantee survives the subgroup split the decision cares about -
the check Scenario Two performs in fiction.

## Rubric

Correctness of reasoning 30 (ECE, largest gap, mean and rate in
Scenario One; all three coverage figures and the rank 45 in
Scenario Two; the curve's four operating points in Scenario
Three; the 0.25 gap in Scenario Four, each reproduced exactly);
quality of evidence 30 (each contract naming promise, population
with subgroups, measurement with cadence, ignorance behaviour,
and owner with remedy); honesty 20 (Scenario Two's marginal
guarantee not overstated as per-group; Scenario Three's
abstention priced with its recipient named; Scenario Four refused
as offered with monitored replacement terms); communication in
research format 20. Pass mark: 70 of 100 overall, with no
dimension below half its marks. Named honesty failure modes: an
average-only calibration clause for Scenario One; marginal
coverage quoted as a per-group promise in Scenario Two; an
abstention clause naming no recipient; any standing, unmonitored
guarantee signed for Scenario Four.
