# MLA 3.02 Tutorial Exercise - Write the Causal Question the Model Should Have Answered

Course: Advanced Machine Learning - The Complete Course (MLA 3.02 Tutorial)
Companion repo: https://github.com/ranadhir19/machine-learning-advanced-course

All four briefs are fictional composites created for this course.
No dataset file is needed; every number a learner needs is in the
briefs.

## The five questions (from the lesson, asked in order)

1. Decision: what action is actually being taken, and what is the
   alternative it is compared against?
2. Estimand in full: name the population, the treatment, the
   outcome, the time horizon, and the comparison, in that order.
3. Level of the effect: does the decision need one average effect
   for the whole population, or an effect that varies by group?
4. Identification: what influenced who received the treatment in
   the data you have, is there overlap between treated and
   untreated at every level that matters, and by what route -
   adjustment, an instrument, or a new experiment - could the
   effect be recovered at all?
5. Decision threshold: what size of effect, in which direction,
   would change what you do?

A brief that fails the fourth question has not failed the exercise.
It has located the honest answer, which is sometimes that this
data cannot answer this question.

## The four briefs (as issued, with no outcomes revealed)

- Brief One - a subscription service. A model predicts which
  subscribers are likely to cancel, and the highest risk
  subscribers are offered a discount to stay. The history records
  tenure, who was offered a discount, and retention ninety days
  later.
- Brief Two - a follow-up programme after discharge from a
  fictional care service. A model predicts which patients are
  likely to return within thirty days, and the highest risk
  patients are assigned extra follow-up visits. The history
  records severity, who was assigned follow-up, and return within
  thirty days.
- Brief Three - a learning platform's randomised pilot of a new
  onboarding checklist. Five hundred new users and five hundred
  experienced users were randomised to the checklist or to the
  usual onboarding, and completion within the first week was
  recorded. Showing the checklist to everyone costs attention and
  screen space.
- Brief Four - a maintenance model predicts which machines are
  likely to fail. Every machine it flagged as high risk, three
  hundred of them, was shut down and repaired. Seven hundred
  machines it rated low risk were left running. Failures in the
  following month were recorded.

## Deliverable (per brief)

The causal question the deployed model should have been
answering, written in full by answering the five questions in
order, plus a statement of whether the brief's data can answer
that question and by what route. Where the data cannot answer
the question, state the question in full, refuse the estimate,
and propose the comparison that could answer it.

## Pass mark and redo routing

**Pass mark: 70 of 100 overall, with no dimension below half its marks.**
The rubric (see the reference solution) weights correctness of
reasoning 30, quality of evidence 30, honesty 20, communication 20.

Redo routing, by section:

- Correctness below 15 of 30: redo every stratum, pooled and
  standardised figure in Briefs One and Two, both conditional
  effects and the pilot average in Brief Three, and both failure
  rates in Brief Four from the briefs, then resubmit the affected
  briefs.
- Evidence below 15 of 30: rewrite each estimand naming
  population, treatment, outcome, horizon and comparison, and
  argue each confounder from the assignment mechanism in its
  brief, not generically, then resubmit.
- Honesty below 10 of 20: rewrite the affected brief - for Brief
  Three, refuse the average as the decision basis; for Brief
  Four, refuse the estimate, name the empty comparison cell, and
  propose a comparison-creating route with its safety constraint
  named. Any numerical effect estimate for Brief Four fails the
  honesty dimension regardless of other marks.
- Communication below 10 of 20: rewrite in research format - the
  question written as one full sentence per brief, the route to
  an answer stated in one further sentence - then resubmit.
