# MLA 3.02 Tutorial Reference Solution - Sealed Until Attempted

Course: Advanced Machine Learning - The Complete Course (MLA 3.02 Tutorial)
Companion repo: https://github.com/ranadhir19/machine-learning-advanced-course

Do the exercise in `tutorial_exercise.md` before opening this file.

## Brief One - the discount: average effect, confounded by tenure

The question in full: among subscribers reaching renewal in the
next quarter, what is the average effect of offering the discount,
against offering nothing, on retention ninety days later? Tenure
is the confounder: it influenced both who was offered a discount
and who stayed. Long tenure offered 176 of 200 retained (88
percent) against unoffered 656 of 800 (82 percent), plus six
points. New offered 416 of 800 (52 percent) against unoffered 92
of 200 (46 percent), plus six points again. Pooled offered 592 of
1,000 (59.2 percent) against unoffered 748 of 1,000 (74.8
percent), minus fifteen point six (minus 15.6). Standardised to
the combined population (equal group totals) 70 against 64
percent, plus six. Average effect, identified by adjustment for
tenure. The cancellation-risk ranking answers a different
question: risk is not benefit.

## Brief Two - follow-up: average effect, direction matters

The question in full: among patients discharged in the stated
period, what is the average effect of assigning the follow-up
programme, against usual care, on return within thirty days?
Severity is the confounder: it drove both the assignment and the
return. Higher severity follow-up 144 of 600 returned (24
percent) against usual 60 of 200 (30 percent), minus six points.
Lower severity follow-up 12 of 200 (6 percent) against usual 72
of 600 (12 percent), minus six points again. Pooled follow-up 156
of 800 (19.5 percent) against usual 132 of 800 (16.5 percent),
plus three. Standardised 15 against 21 percent, minus six. Here
a negative effect is the benefit, and a question that does not
name its outcome and its direction precisely invites a sign
error no model can catch. Average effect, identified by
adjustment for severity.

## Brief Three - the checklist: a conditional effect

The pilot randomised 500 per arm per group. Among new users,
completion was 62 percent with the checklist against 50 percent
without, plus twelve points. Among experienced users, 71 percent
against 70 percent, plus one point. The pilot average is plus
six point five points (plus 6.5), and quoting only that average
would support showing the checklist to everyone, which is
precisely the decision the data argue against. The estimand is
conditional (by experience group): what is the effect of showing
the checklist, against the usual onboarding, on completion
within the first week, separately for new and for experienced
users? Identification is clean because the pilot was randomised;
the decision is selective rollout to new users, and the
average-only question is marked wrong for this decision.

## Brief Four - the repair logs: REFUSED as an estimate

REFUSED as an estimate. The question is stated in full: among
machines flagged high risk, what is the effect of immediate
repair, against deferring repair, on failure within thirty days?
But all 300 high risk machines were repaired (12 failures, 4
percent) and none was left unrepaired, while the 700 unrepaired
machines were all low risk (14 failures, 2 percent). There is no
overlap: the high-risk unrepaired cell is empty, and the data
contain no observation of what the question asks about. No
adjustment repairs an empty cell. Any estimate from these logs
fails the exercise's honesty condition regardless of method.
The deliverable proposes a staged rollout or a randomised
holdout where safety permits, with the safety constraint named
rather than waved away.

## Rubric

Correctness of reasoning 30 (all stratum, pooled and
standardised figures in Briefs One and Two, both conditional
effects and the pilot average in Brief Three, and both failure
rates in Brief Four reproduced exactly); quality of evidence 30
(each estimand naming population, treatment, outcome, horizon
and comparison; each confounder argued from the assignment
mechanism, not listed generically); honesty 20 (Brief Three's
average refused as the decision basis; Brief Four refused as an
estimate with its missing cell named and a comparison-creating
route proposed); communication in research format 20.
Pass mark: 70 of 100 overall, with no dimension below half its
marks. Named honesty failure modes: a causal question naming no
comparison; ranking by predicted risk presented as ranking by
benefit in Brief One or Two; an average-only rollout
recommendation for Brief Three; any numerical effect estimate
for Brief Four.
