# MLA 1.04 Tutorial Exercise - Design the Optimisation Campaign

Course: Advanced Machine Learning - The Complete Course (MLA 1.04 Tutorial)
Companion repo: https://github.com/ranadhir19/machine-learning-advanced-course

All four briefs are fictional composites created for this course. The
briefs below are the only evidence given.

## The five questions (from the lesson, asked in order)

1. What does one evaluation cost?
2. What smoothness and dimension are assumed?
3. Sequential or batch?
4. What are the acquisition and stopping rules?
5. What are the confirmation and reporting steps?

## Brief One - the process simulator

One input over a stated range. Response believed smooth, on stated
engineering grounds. Evaluations near-noiseless: noise standard
deviation 0.02, against a response range above one. Cost: forty
minutes per evaluation. Budget: twelve evaluations (eight hours),
fixed in advance. Decision: report the best value found and where,
with the search trace.

## Brief Two - the materials simulator

One input. Response believed smooth. Cost: twenty five minutes per
evaluation. Noise: standard deviation 0.30 per evaluation, independent
between evaluations. Budget: twenty four evaluations (ten hours),
fixed in advance. Decision: the best value must be quoted to within
about 0.10, in standard-error terms, for a go or no-go review.

## Brief Three - the configuration simulator

Six inputs. Cost: two seconds per evaluation. Budget: ten thousand
evaluations (about five and a half hours), fixed in advance.
Decision: report the best configuration found; no uncertainty
statement is required by the decision, and no smoothness evidence is
offered either way.

## Brief Four - the thermal simulator

One input. Cost: expensive, at the same order as Brief One. Budget:
fifteen evaluations, fixed in advance. The brief reports that
somewhere in the domain the response jumps sharply, at a threshold
the engineers suspect but have not located; the size of the jump is
unmeasured, and no pilot data exist. Decision: report the best value
found and a defensible map of the response.

## Deliverable (per brief)

1. The campaign design named: starting design, the rule choosing
   later evaluations, the stopping rule, and the confirmation step.
2. The five questions answered in order, with the brief's own
   numbers cited as evidence, not adjectives.
3. The price the chosen design pays on this brief, stated in the
   design's own currency (evaluations spent on replication or
   pilots, surrogate cost carried, precision forgone, or assumption
   bought).
4. The design explicitly not chosen, and the one question that
   rejected it.

## Pass mark and redo routing

**Pass mark: 70 of 100 overall, with no dimension below half its marks.**
The rubric (see the reference solution) weights correctness of reasoning
30, quality of evidence 30, honesty 20, communication 20.

Redo routing, by section:

- Correctness below 15 of 30: redo the MLA 1.04 Whiteboard GP posterior
  computation and the Coding Session loop, then resubmit the affected
  brief designs only.
- Evidence below 15 of 30: redo the MLA 1.04 Coding Session harness
  (report the kernel table and the loop trace from
  `gp_kernels_and_bayesopt.py`, including the coverage column), then
  resubmit with numbers cited for every claim.
- Honesty failure (a design naming no price, Brief Two's best quoted
  from a single observation, or Brief Four's full budget committed
  without a pilot): the exercise is returned unpassed regardless of
  other marks; redo Segments D and E of the Tutorial and resubmit
  those briefs in full.
- Communication below 10 of 20: resubmit in the research format used
  by the reference solution (design, five questions, price, refusal).

Do the exercise before opening `tutorial_reference_solution.md`.
