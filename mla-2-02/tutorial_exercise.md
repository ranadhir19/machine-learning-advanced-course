# MLA 2.02 Tutorial Exercise - Match the Generation Requirement to the Family, and Name the Price

Course: Advanced Machine Learning - The Complete Course (MLA 2.02 Tutorial)
Companion repo: https://github.com/ranadhir19/machine-learning-advanced-course

All four briefs are fictional composites created for this course.
Each brief's requirement and budget ship with the brief, and the
Coding Session's measured figures below are the only performance
evidence given. The full requirement table is in
`generation_requirements.csv`.

## Measured evidence (from the MLA 2.02 Coding Session harness)

Held-out per-point scores: true model -1.887 nats; flow exact log
likelihood -1.986; autoencoder likelihood estimated by importance
weighting with 200 latent samples per point -2.067; autoencoder
bound (its training objective, reported as a bound, never as a
likelihood) -2.239. Derived: bound pessimism 0.172; flow ahead of
the autoencoder estimate by 0.081; flow short of the truth by
0.099. Sample audit (600 samples per model, scored under the true
density): flow samples average -2.009 with 15.8 percent where the
true log density is below -3 (about 95 of 600); autoencoder samples
average -2.619 with 33.5 percent there (about 201 of 600, a waste
rate about 2.1 times the flow's). Parameters: autoencoder 2,502;
flow 7,308 (about 2.9 times). Training passes: autoencoder 300;
flow 400. Collapse diagnostic: mean divergence per latent dimension
0.867 and 1.045 - both dimensions active on this instrument.
Common-footing check: 200 importance samples per point scores 600
points with 120,000 latent draws.

## The four questions (from the lesson, asked in order)

1. What will the output be spent on?
2. Is a likelihood owed, or will a bound do - and what does the
   common-footing check cost if one is needed?
3. Must the latent be smaller than the data, or must the
   transformation preserve dimension?
4. Which characteristic failure does the requirement least forgive?

## Brief One - threshold scoring

Each incoming record must be scored by a number a fixed threshold
acts on, thousands of times a day; the score is the product. A
bound whose cheaply reported value sits 0.172 nats from the
estimated likelihood on the course instrument, by an amount that
varies between models, cannot carry a fixed threshold.

## Brief Two - latent exploration

A design team explores generated configurations through a
two-dial latent space: paths, neighbours, interpolation. The
latent must be smaller than the data. A flow's invertible
construction preserves the data's dimension by design.

## Brief Three - sample precision under a test budget

Generated candidates feed an expensive downstream test; candidates
landing between the real modes waste one test each. The deciding
evidence is the sample audit: 15.8 percent wasted for the flow
against 33.5 percent for the autoencoder, about 95 against about
201 of every 600 candidates.

## Brief Four - exact score and compressed latent, together

A research group demands both Brief One's exact threshold score
and Brief Two's compressed latent from one model in this topic.
The four questions collide: exactness points to the flow,
compression to the autoencoder, and each family's construction
forbids the other's property. The deliverable is a
governing-requirement statement and a named surrender, not a
family name alone.

## Deliverable (per brief)

1. What the output will be spent on, stated in one sentence.
2. The chosen family.
3. The price, named in the topic's measured currency.
4. One choice explicitly not taken, with the reason.

Plus, for Brief Four: the requirement that governs, and the
surrender the choice makes, stated explicitly.

## Pass mark and redo routing

**Pass mark: 70 of 100 overall, with no dimension below half its marks.**
The rubric (see the reference solution) weights correctness of
reasoning 30, quality of evidence 30, honesty 20, communication 20.

Redo routing, by section:

- Correctness below 15 of 30: redo the MLA 2.02 Whiteboard VAE
  objective derivation and the board check in `vae_and_flow.py`,
  then resubmit the affected briefs.
- Evidence below 15 of 30: re-derive every quoted figure from the
  Coding Session's printed tables (bound gap 0.172, margin 0.081,
  shortfall 0.099, parameter ratio about 2.9, low-density counts
  about 95 and about 201 of 600) and cite the figure behind each
  price, then resubmit.
- Honesty below 10 of 20: rewrite the affected brief naming the
  price, the remainder and, for Brief Four, the surrender,
  explicitly. Quoting the bound as a likelihood, hiding the losing
  family's measured advantage, or claiming both of Brief Four's
  requirements from one family fails the honesty dimension
  regardless of other marks.
- Communication below 10 of 20: rewrite in research format -
  requirement, choice, measured price, rejected alternative -
  one short section per brief, then resubmit.
