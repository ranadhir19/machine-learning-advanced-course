# MLA 1.03 Tutorial Reference Solution - Sealed Until Attempted

Course: Advanced Machine Learning - The Complete Course (MLA 1.03 Tutorial)
Companion repo: https://github.com/ranadhir19/machine-learning-advanced-course

Open this file only after attempting the exercise in
`tutorial_exercise.md`. All four cards are fictional composites created
for this course.

## Card One - exact conjugate update

The posterior is arithmetic: prior Beta(4, 16) with eighteen finishes in
sixty gives Beta(22, 58) - mean 0.275, mode 0.269, standard deviation
about 0.050. The exact probability that the rate clears thirty percent
is 0.299, and the ninety five percent interval runs from about 0.183 to
about 0.377.

- Method: the closed-form conjugate update.
- Price: none beyond the prior itself, which is stated on the card.
- Refused: sampling, which adds Monte Carlo error to an answer that can
  be held exactly; and any approximation, which would understate an
  interval that can be stated exactly. On this card, machinery is the
  forbidden move. Question One rejects both.

## Card Two - direct computation on a grid (quadrature)

No conjugate family applies, but the problem has one parameter, so the
posterior is computed on a fine grid over the log rate: posterior mean
log rate 0.319, posterior standard deviation 0.149, and the probability
the rate exceeds 1.5 per day is 0.285.

- Method: direct numerical integration on a grid, to a stated tolerance.
- Price: the grid's resolution, chosen and reported; the computation is
  exact up to that tolerance.
- Refused: sampling (a noisy answer where a computable one exists) and
  variational approximation (an unneeded approximation in one
  dimension). Question Two - dimension and shape - rejects both.

## Card Three - variational inference, with its debt named

Scale and clock leave no other route: 150,000 factor vectors times
sixteen factors is 2.4 million latent parameters, forty million
interactions, and a two-hour nightly refit window. The decision the
posterior feeds is a ranking, which can afford the approximation's
measured price.

- Method: variational inference with a factorised family.
- Price, in the method's own currency: the bound sits below the true
  log evidence by an unmeasured gap on this problem, and the factorised
  variances understate the real uncertainty - on the Coding Session's
  instrument the factorised family kept about twenty eight percent of
  the exact marginal variance. Both are accepted only under two
  conditions: the bound is reported beside a held-out predictive check,
  and the understated variances are named as debt, never spent as
  exact.
- Refused: sampling and exact computation, rejected by Question Three -
  neither fits two point four million parameters inside the nightly
  window.

## Card Four - sampling from the posterior itself

The deliverable is the accuracy of a joint tail probability, and the
posterior is correlated and heavy-tailed by construction. The Coding
Session measured what a factorised approximation does to exactly this
shape: it kept about twenty eight percent of the exact variance and
mispriced predictions direction by direction. The tail is where this
decision lives, so the approximation is disqualified by Question Four.

- Method: sampling from the posterior, run overnight with chains
  started apart, agreement between chains checked, and the Monte Carlo
  error on the quoted tail probability stated beside it.
- Price: Monte Carlo error, bounded by the overnight budget and
  reported, not hidden.
- Refused: the factorised variational route, rejected by Question Four
  - what the uncertainty will be spent on. A defence that chooses it
  without addressing the tail fails the honesty dimension regardless
  of its other marks.

## Rubric

Correctness of reasoning 30; quality of evidence (the four questions
answered with the card's numbers) 30; honesty (the price of the chosen
method stated, and any genuinely underdetermining feature reported
rather than papered over) 20; communication in research format 20.
Pass mark: 70 of 100 overall, with no dimension below half its marks.
A defence that names no price for its chosen method, or that selects a
factorised approximation for Card Four without addressing the tail,
fails the honesty dimension regardless of its other marks.
