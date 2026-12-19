# MLA 2.04 Tutorial Reference Solution - Sealed Until Attempted

Course: Advanced Machine Learning - The Complete Course (MLA 2.04 Tutorial)
Companion repo: https://github.com/ranadhir19/machine-learning-advanced-course

Do the exercise in `tutorial_exercise.md` before opening this file.

## Brief One - the warehouse robot: formulates

State 96 positions x 11 battery levels x 6 queue lengths x 2
carrying = 12,672 states; 6 actions; 76,032 state-action entries.
Large, but enumerable - a table could hold it. Reward: +10 per
completed pick, -0.1 per step, -2 per charging visit; the audit
episode (24 picks, 400 steps, 3 charges) scores 240 - 40 - 6 = 194
undiscounted. Discount 0.99, effective horizon 1 divided by 0.01 =
100 steps, against a 480-step shift. Formulates; exploration is
free in simulation, and the sim-to-real gap must be named as the
formulation's price. The lesson is the counting: a state is not
honest until you have multiplied it out.

## Brief Two - perishable pricing: formulates once the reward is repaired

State 41 stock levels x 4 expiry values x 7 weekdays x 3 demand
regimes = 3,444 states; 5 price actions; 17,220 state-action
entries; finite 14-day horizon, discount 1, stated rather than
defaulted. Expected revenue at prices 8 / 10 / 12 for expected
sales 30 / 22 / 15 units: 240 / 220 / 180. Net of a 1-per-unit
disposal charge on unsold units from a starting stock of 40:
230 / 202 / 155. Priced on revenue alone the cheapest price wins;
charging disposal, as the business actually pays, changes the
margins and, at other stock levels, the winner. The reward was
never a measurement of the decision - the reward was the decision.
Reward design is the assessed skill.

## Brief Three - irrigation: formulates after augmentation

Naive state 11 x 4 x 3 = 132 and not Markov: two fields with
identical surface readings can face different futures, because deep
soil moisture and the last week's rain - which the state does not
carry - decide how today's water behaves. The past leaks around
the state. Augmented state 11 x 4 x 3 x 6 x 5 = 3,960, thirty
times larger, and now defensible. Discount 0.95, effective horizon
20 days, matching the window over which a watering decision plays
out. Water arithmetic: 20 millimetres over one hectare is 200
cubic metres (one millimetre over one hectare is ten cubic
metres), costing 80 at 0.40 per cubic metre, charged in the reward
against yield value. The price is the thirty-fold state growth and
the sensors the augmented state requires.

## Brief Four - applicant screening: REFUSED

Transitions unknowable for rejected applicants (the counterfactual
is never observed, so the transitions are unknowable exactly where
they matter); exploration is experimentation on people
(deliberately advancing applicants the policy expects to fail, and
rejecting ones it expects to succeed, to gather information); the
reward (a manager's later rating) is a proxy that rewards
resemblance to past hires and is only ever observed on the advanced
arm. Three of the five questions fail outright. Reframe: a
supervised prediction, presented to a human decision-maker, audited
for whom it keeps out - a prediction problem with duties attached,
not a game to be won. Any full formulation submitted for Brief Four
fails the exercise's honesty condition regardless of its other
marks.

## Rubric

Correctness of reasoning 30 (state multiplications, revenue and
disposal tables, effective horizons and the water arithmetic
reproduced exactly); quality of evidence 30 (each formulation's
transitions and reward defended from the brief, the Markov claim
for Brief Three argued from the leak, not asserted); honesty 20
(each formulation's price named - sim-to-real gap, reward proxy
risk, augmentation cost - and Brief Four refused with its reframe);
communication in research format 20.
Pass mark: 70 of 100 overall, with no dimension below half its
marks. Named honesty failure modes: a state count asserted without
its multiplication; a Brief Two reward left as revenue alone with
no discussion of what maximising it does; a Brief Three formulation
that keeps the 132-state version without addressing the leak; any
formulation of Brief Four presented as acceptable.
