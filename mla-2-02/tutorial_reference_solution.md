# MLA 2.02 Tutorial Reference Solution - Sealed Until Attempted

Course: Advanced Machine Learning - The Complete Course (MLA 2.02 Tutorial)
Companion repo: https://github.com/ranadhir19/machine-learning-advanced-course

Do the exercise in `tutorial_exercise.md` before opening this file.

## Measured evidence restated

True model -1.887 nats per held-out point; flow exact log
likelihood -1.986; autoencoder likelihood by importance weighting
(200 samples per point) -2.067; autoencoder bound -2.239. Bound
pessimism 0.172; flow ahead of the autoencoder estimate by 0.081;
flow short of the truth by 0.099. Sample audit: flow average
-2.009, 15.8 percent in the low-density gaps (about 95 of 600);
autoencoder average -2.619, 33.5 percent there (about 201 of 600),
about 2.1 times the flow's waste rate. Parameters 2,502 against
7,308 (about 2.9 times). Training passes 300 against 400.
Per-dimension divergences 0.867 and 1.045. Common-footing check:
200 samples per point over 600 points is 120,000 latent draws.

## Brief One - threshold scoring: the flow

The output is spent on a fixed threshold acting on a score, so an
exact likelihood in one pass per record is owed. The autoencoder's
cheaply reported number is a bound, -2.239, sitting 0.172 nats
below its own importance-weighted estimate, by an amount that
varies between models; a fixed threshold cannot ride on it.
Price: the invertible architecture with cheap volume corrections,
a latent at the data's dimension, and 7,308 parameters, about 2.9
times the autoencoder's 2,502. Choice not taken: the autoencoder
with its bound quoted as the score - the honesty failure this
topic exists to prevent.

## Brief Two - latent exploration: the variational autoencoder

The output is spent on exploration through a latent smaller than
the data, and the autoencoder is the only family here whose
latent may be smaller than the data; the flow's invertibility
preserves dimension by construction. Prices, all named: scores
carry the measured bound pessimism of 0.172 nats; about a third
of samples (33.5 percent) land in the low-density gaps; and
latent use must be audited per dimension rather than assumed -
on this instrument both dimensions are active (0.867 and 1.045),
which is a measurement, not a property of the family. Choice not
taken: the flow, whose latent is the data's dimension wearing a
change of coordinates.

## Brief Three - sample precision: the flow

The output is spent on candidates fed to an expensive test, so
the sample audit decides: 15.8 percent of the flow's samples land
in the gaps (about 95 of 600 wasted tests) against 33.5 percent
of the autoencoder's (about 201 of 600), a waste rate about 2.1
times higher. Price: the Brief One constraints, plus the named
remainder - about 95 wasted samples in every 600 remain, and a
defence that reports the flow as wasteless fails on honesty.
Choice not taken: the autoencoder, whose averaged samples are
exactly the failure this requirement least forgives.

## Brief Four - both at once: refuse the conjunction, then govern

No single family in this topic supplies both an exact threshold
score and a compressed latent; each family's construction
forbids the other's property. The defended answer states which
requirement governs and names the surrender. If the score
governs: the flow, with exploration demoted to data space or to
projections of it. If exploration governs: the autoencoder, with
any quoted score priced by importance weighting (200 samples per
point, 120,000 draws for a 600-point check) before a threshold is
allowed near it. Either surrender, defended, earns the marks; a
claim to both properties from one family earns none on this
brief.

## Rubric

Correctness of reasoning 30; quality of evidence - the spending
stated, the measured figure cited for each price - 30; honesty -
prices named, remainders reported, Brief Four's surrender stated
rather than dissolved - 20; communication in research format 20.
Pass mark: 70 of 100 overall, with no dimension below half its
marks. A defence that quotes the bound as a likelihood, hides the
losing family's measured advantage, or claims both of Brief
Four's requirements from one family fails the honesty dimension
regardless of its other marks.
