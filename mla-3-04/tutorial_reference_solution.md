# MLA 3.04 Tutorial Reference Solution - Sealed Until Attempted

Course: Advanced Machine Learning - The Complete Course (MLA 3.04 Tutorial)
Companion repo: https://github.com/ranadhir19/machine-learning-advanced-course

Do the exercise in `tutorial_exercise.md` before opening this file.
The assigned paper is a fictional composite created for this course.

## Claim box - 88 against 82, shrunk

The remembered version says a new training method improves
accuracy by six points. The tested version is narrower in four
places: one classification benchmark of 600 test cases, not
classification in general; one named baseline configuration, tuned
with 5 configurations tried, while the method was tuned with 60;
the six points are 36 cases, 528 against 492, on this test set
under this split; and the method is two components (X confidence
penalty, Y curriculum reweighting) sold as one claim. Written
honestly: on this benchmark and split, this pair of components,
tuned twelve times as hard as its baseline, scored six points
higher.

## Mechanism box - two stories that predict different things

Story one: the confidence penalty prevents overconfident errors,
so the gain should concentrate where the baseline is confidently
wrong, and calibration should improve alongside accuracy. Story
two: the curriculum reweighting spends training on hard cases
late, so the gain should concentrate on the hard subgroup, and
removing the reweighting should remove the hard-case gain
specifically. The dossier's split tests story two's geography: on
the 400 easy cases the baseline scores 360 and the method 372, a
gain of 12; on the 200 hard cases the baseline scores 132 (66
percent) and the method 156 (78 percent), a gain of 24 - two
thirds of the total gain on one third of the cases. That is
consistent with story two and silent about story one: the dossier
reports no calibration measurement and no confident-error count,
so story one stands as a recorded debt, not a finding.

## Evidence box - price the gain from the discordant cases

Paired counts: 480 both right, 60 both wrong, 48 method only, 12
baseline only. Only 60 discordant cases carry the entire claim.
36 cases over 600 is 6.0 points; the paired standard error is
the square root of 60 divided by 600, about 0.0129, and the 95
percent interval runs from about 3.5 to 8.5 points. The unpaired
interval a hurried reader would compute from the two accuracies
alone, about 2 to 10 points, is wider because the shared cases do
not cancel. The evidence box therefore says the gain on this
split is real in direction and loosely known in size, and nothing
yet about whether it belongs to the components, to the tuning
asymmetry, or to the split itself.

## Ablation box - a ladder that does not add up

Full method 528. Removing X, leaving Y alone, costs 18 cases,
down to 510. Removing Y, leaving X alone, costs 6 cases, down to
522. Read individually: X alone scores 498, a gain of 6 cases;
Y alone scores 505, a gain of 13. Separately the components gain
6 and 13, 19 together; jointly they gain 36. The interaction is
17 cases, owned by neither component alone. The ladder therefore
forbids two sentences: that each component works, full stop, and
that their contributions sum to the method. What the exhibits
support is a modest curriculum effect, a small penalty effect,
and a large unexplained cooperation between them.

## Gap box - four gaps, one strongest, one first rebuild

Gap one, the tuning asymmetry: 60 configurations for the method
against 5 for the baseline; closing it by tuning the baseline to
the same budget could leave the six points surviving, shrunk, or
gone - no other gap can change the headline as completely. Gap
two, the unexplained interaction of 17 cases, closed by a
designed run varying each component's strength. Gap three, the
unmeasured first story: no calibration or confident-error
exhibit exists. Gap four, durability: three training seeds score
528, 524 and 531, a range of 7 cases, reported without any second
split, so split luck is unpriced. Ranked by belief-change, gap
one is strongest, and also the cheapest to close. The Capstone 3
seed is therefore a sentence: whether the assigned method's gain
survives an equally tuned baseline, on a second split, with the
prediction recorded before the run. The single number to rebuild
first is the headline itself: 528.

## Rubric

Correctness of reasoning and implementation 30; quality of
evidence (experimental design, controls, ablations) 30; honesty
(assumptions stated, discrepancies and limitations reported) 20;
communication in research format 20. Pass mark: 70 of 100
overall, with no dimension below half its marks. Named honesty
failure modes: quoting the six-point gain without its tuning
asymmetry; crediting each component separately from a ladder
whose interaction is 17 cases; ranking gaps by ease while
calling it belief-change; a Capstone 3 sketch with no prediction
recorded in advance.
