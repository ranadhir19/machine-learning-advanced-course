# MLA 1.03 Tutorial Exercise - Choose the Inference Method, Defend the Choice

Course: Advanced Machine Learning - The Complete Course (MLA 1.03 Tutorial)
Companion repo: https://github.com/ranadhir19/machine-learning-advanced-course

All four cards are fictional composites created for this course. The cards
below are the only evidence given.

## The four questions (from the lesson, asked in order)

1. Is an exact answer available for this problem?
2. What are the dimension and the shape of what must be inferred?
3. What do the scale and the clock permit?
4. What will the uncertainty be spent on?

## Card One - the onboarding trial

Prior belief: about twenty percent of new accounts finish setup, stated
as a Beta prior with parameters four and sixteen (prior mean 0.20, the
weight of twenty past accounts). Data: sixty new accounts observed,
eighteen finish setup. Decision: whether the completion rate clears
thirty percent; the quoted number will be the probability that it does.
No clock constraint; the answer is computed once.

## Card Two - the counting process

Thirty days of event counts, forty seven events in total. Quantity of
interest: a daily rate. Prior: on the logarithm of the rate, normal with
centre minus one and standard deviation 0.5, because the team's knowledge
is multiplicative (the rate might plausibly halve or double). No
conjugate family applies. Decision: a capacity plan that needs the
probability the rate exceeds 1.5 per day. One parameter; the answer is
computed once, offline.

## Card Three - the recommendation system

One hundred twenty thousand users and thirty thousand items, sixteen
latent factors each: 2.4 million latent parameters. Forty million
observed interactions. Refit window: two hours, nightly. Decision fed by
the posterior: a ranking of items per user. No individual probability is
quoted to any user or reviewer.

## Card Four - the multi-site study

Twelve parameters, four hundred twenty observations, no conjugate
structure; the posterior is expected to be strongly correlated across
parameters and heavier in one tail than a Gaussian, because the sites
share one estimated variance. Decision: a safety review needing a joint
tail probability - the chance the effect is harmful while the
between-site spread is large, together. Compute budget: one overnight
run. Accuracy of that tail probability is the deliverable.

## Deliverable (per card)

1. The inference method named.
2. The four questions answered in order, with the card's own numbers
   cited as evidence, not adjectives.
3. The price the chosen method charges on this problem, stated in the
   method's own currency (error added, variance understated, window
   consumed, or assumption bought).
4. The method explicitly not chosen, and the one question that rejected
   it.

## Pass mark and redo routing

**Pass mark: 70 of 100 overall, with no dimension below half its marks.**
The rubric (see the reference solution) weights correctness of reasoning
30, quality of evidence 30, honesty 20, communication 20.

Redo routing, by section:

- Correctness below 15 of 30: redo the MLA 1.03 Whiteboard conjugate
  update and ELBO derivation, then resubmit the affected card defences
  only.
- Evidence below 15 of 30: redo the MLA 1.03 Coding Session harness
  (report the bound beside the log evidence from
  `exact_vs_variational.py` and state where the gap sits), then
  resubmit with numbers cited for every claim.
- Honesty failure (a defence naming no price for its chosen method, or
  a factorised choice for Card Four without addressing the tail): the
  exercise is returned unpassed regardless of other marks; redo
  Segments D and E of the Tutorial and resubmit those cards in full.
- Communication below 10 of 20: resubmit in the research format used by
  the reference solution (method, four questions, price, refusal).

Do the exercise before opening `tutorial_reference_solution.md`.
