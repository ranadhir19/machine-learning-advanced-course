# MLA 2.01 Tutorial Exercise - Choose the Attention Variant and Defend It

Course: Advanced Machine Learning - The Complete Course (MLA 2.01 Tutorial)
Companion repo: https://github.com/ranadhir19/machine-learning-advanced-course

All four briefs are fictional composites created for this course. The
briefs below, with their lengths, budgets and task structures, are
the only evidence given. Memory figures price stored scores only, at
two bytes an entry, for one layer; the full table is in
`attention_bills.csv`.

## The four questions (from the lesson, asked in order)

1. What is the attention bill at the deployment length?
2. What retrieval does the task actually need?
3. How far beyond the training length must the positional scheme
   survive?
4. If the computation changes, what assumption is bought, and what
   is the smallest test that would expose it?

## Brief One - support-ticket classifier

Reads at most 512 tokens; trained and deployed at the same length;
modest budget; signals mostly local phrases. Full attention: 262,144
score entries per head, about 0.52 megabytes of scores per head
(about 4.19 megabytes across eight heads).

## Brief Two - contract-review tool

Must read 32,768 tokens in one pass; the stated budget cannot hold
full attention. Full attention: 1,073,741,824 score entries per head,
about 2.15 gigabytes of scores per head (about 17.18 gigabytes
across eight heads, one layer, scores only). Task structure as
stated: most clauses are interpreted locally; a small set of defined
terms links across the document.

## Brief Three - time-series model, length extrapolation

Trained at length 2,048; deployed without retraining at length
8,192, four times the training length. The stated budget, with a
memory-efficient exact implementation, can pay the deployment bill:
4,194,304 entries per head at training length, 67,108,864 at
deployment length, a 16-fold growth. Positional schemes on the card:
learned embeddings (defined only at trained positions), sinusoidal
patterns, rotary rotations, distance-penalty bias.

## Brief Four - code assistant over one repository file

Deployment length 16,384 tokens; tight budget; the deciding
reference (a definition, a call site, a configuration value) can sit
at any position, and a wrong retrieval is a wrong answer. Full
attention: 268,435,456 score entries per head, about 0.54 gigabytes
of scores per head (about 4.29 gigabytes across eight heads, one
layer, scores only). A window of 1,024 would give 16,777,216 entries
per head, a 16-fold cut, and would exclude every reference more than
1,024 positions away.

## Deliverable (per brief)

1. The attention bill at the deployment length, computed and shown.
2. The chosen attention variant and positional scheme.
3. The assumption any changed computation buys, with the smallest
   test that would expose it if false.
4. One choice explicitly not taken, with the reason.

Plus the paper-lens task: state the claim from the attention paper
(Vaswani and colleagues, 2017) you would check first, and sketch the
smallest inspection that could settle it on a model of your own.

## Pass mark and redo routing

**Pass mark: 70 of 100 overall, with no dimension below half its marks.**
The rubric (see the reference solution) weights correctness of
reasoning 30, quality of evidence 30, honesty 20, communication 20.

Redo routing, by section:

- Correctness below 15 of 30: redo the MLA 2.01 Whiteboard attention
  computation and the Coding Session board check in
  `transformer_from_scratch.py`, then resubmit the affected briefs
  only.
- Evidence below 15 of 30: recompute every bill from the lengths in
  `attention_bills.csv` and cite the computed figure for every claim,
  then resubmit.
- Honesty failure (a defence quoting a bill it did not compute,
  hiding the assumption behind a changed computation, or windowing
  Brief Four without addressing any-position retrieval): the
  exercise is returned unpassed regardless of other marks; redo
  Segments B and F of the Tutorial and resubmit those briefs in
  full.
- Communication below 10 of 20: resubmit in the research format used
  by the reference solution (bill, choice, assumption and test,
  refusal).

Do the exercise before opening `tutorial_reference_solution.md`.
