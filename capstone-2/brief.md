# Capstone 2 Brief - From Scratch, With Ablations

Course: Advanced Machine Learning - The Complete Course (Capstone 2,
closing Module 2)
Companion repo: https://github.com/ranadhir19/machine-learning-advanced-course

Capstone 1 asked you to reproduce a claim. This capstone asks for the
next step: build one frontier artefact yourself, from scratch, at
teaching scale, then take it apart - one component at a time - to
learn which parts are actually carrying the result. A build you have
never ablated is a build you do not yet understand.

## The shortlist (choose one)

Each artefact was already built from scratch by a Module 2 Coding
Session; its measured numbers are your reference.

- Option One - the variational autoencoder (MLA 2.02). Plain-NumPy
  VAE on the course's three-component mixture (component standard
  deviation 0.35, 1,500 training points, seed 20261216, 600 held
  out). Reference numbers: held-out bound -2.239; importance-weighted
  likelihood estimate -2.067 against the true model's -1.887; 33.5
  percent of samples in the low-density gaps; per-dimension
  divergences 0.867 and 1.045 (both latent dimensions active); 2,502
  parameters counted by the code.
- Option Two - the diffusion model (MLA 2.03). Plain-NumPy diffusion
  model on the same mixture, its forward process first checked
  against the Whiteboard's hand computation. Reference numbers:
  component shares 0.302, 0.357 and 0.342 (no component dropped);
  average distance to nearest centre 0.460 against real data's 0.453;
  15.2 percent of samples in the low-density gaps; fifty network
  evaluations per sample, against the adversarial model's one.
- Option Three - the RL agent (MLA 2.04). Tabular Q-learning and a
  policy-gradient agent on the Whiteboard's two-state world, graded
  against value iteration's exact answer (optimal values 10.635 and
  9.890). Reference numbers: Q-learning's largest error falls from
  about 6.98 at one hundred episodes to 0.21 at three thousand; a
  learned baseline cuts the policy gradient's mean squared step from
  about 0.0405 to about 0.0029 (roughly fourteen times smaller); both
  policy runs end at episode returns of about 10.65.

The grade does not depend on which you choose. It depends on how
faithfully you build it and how honestly you take it apart.

## What from scratch and faithful mean here

From scratch has a strict meaning in this capstone. The mechanism is
your own code: the encoder, the decoder and the sampling step; the
noise schedule and its reversal; or the update rules themselves. No
library model may do the mechanism's work for you. Ordinary array
arithmetic is allowed, and an optimiser is allowed, provided you
could state what it does - and provided you name it in the report.

Faithful means the design follows its source: the source paper or
lesson design is cited as the idea you implemented, and its
load-bearing choices are present in your build, or their absence is
itself one of your ablations. What faithfulness never means is
copying: no text, no figure and no code is reproduced from any
source; the report must make your own hand visible.

## The ablation study (at least two, prediction first)

From the menu for your artefact, choose at least two ablations:

- Option One: the divergence charge (removed, or weighted four
  times), or the latent dimension (halved).
- Option Two: the number of diffusion steps (halved), or the
  schedule (constant against varied).
- Option Three: the baseline (removed), or exploration (removed
  after an initial period).

For each ablation, record your prediction before the run: what will
change, what will not, and which measurement will decide. Then change
that one component, rerun the identical build, and report the
measured outcome against your prediction. An ablation is not a
demonstration that the full model wins. It is a measurement of what
one part contributes - and sometimes the measurement will say the
part contributes less than the design story claims. That result
belongs in your report as much as a confirming one.

## The deliverable

A research-style report in this repository, following
report_template.md, with five sections: artefact and source design
(with its assumptions), implementation (exact enough to rerun
unaided, with the faithfulness checks - board checks and gradient
audits - reported), reference comparison (your numbers beside the
Coding Session's reference numbers), ablation study (each ablation's
advance prediction, measured outcome, and interpretation, including
ablations whose results cut against the design), and limitations.
Submit it as an entry under capstone-2/submissions/.

## Grading and the pass mark

**Pass mark: 70 of 100 overall, with no dimension below half its marks.**
The rubric is in rubric.md: correctness of reasoning and
implementation 30 percent; quality of evidence 30 percent; honesty
20 percent; communication in research format 20 percent, applied to
faithfulness, ablation design and interpretation.

Two failures override the arithmetic. Reporting a number you did not
obtain fails the capstone outright. So does omitting a known
discrepancy - and in this capstone that includes running an ablation
and then quietly dropping it because its result embarrassed the
design. An ablation that refutes your prediction, reported and
interpreted, is a finding, and findings pass.

## Practical rules

Keep the reference build's settings beside your own; a number
without its settings is not evidence. Run the faithfulness checks
before you train anything, as the Coding Sessions did. Do not start
the ablations until the full build's reference comparison exists; an
ablation of an unmeasured build measures nothing. The companion
Walkthrough video works Option One through its build and three
ablations in the open (its harness is vae_ablation.py in this
folder), so watch it before you finalise your ablation design.
