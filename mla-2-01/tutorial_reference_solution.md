# MLA 2.01 Tutorial Reference Solution - Sealed Until Attempted

Course: Advanced Machine Learning - The Complete Course (MLA 2.01 Tutorial)
Companion repo: https://github.com/ranadhir19/machine-learning-advanced-course

Open this file only after attempting the exercise in
`tutorial_exercise.md`. All four briefs are fictional composites
created for this course. Every figure below is computed from the
shipped lengths in `attention_bills.csv`.

## Brief One - restraint

- Bill: 512 squared equals 262,144 score entries per head, about
  0.52 megabytes of scores per head at two bytes an entry.
- Choice: full exact attention; learned or sinusoidal position -
  deployment never leaves the trained length, so both survive.
- Price: none bought. Any efficient variant here purchases an
  assumption nobody needed and spends budget the other briefs need.
- Refused: windowed or linear attention, rejected by Question One -
  the bill is already trivial.

## Brief Two - windowed, with summary positions

- Bill: 32,768 squared equals 1,073,741,824 entries per head, about
  2.15 gigabytes of scores per head and about 17.18 gigabytes across
  eight heads for one layer, scores only. Exact attention does not
  fit the stated budget.
- Choice: windowed attention at width 512 (32,768 times 512 equals
  16,777,216 entries per head, a 64-fold reduction), plus a small set
  of summary positions every position may attend to (at 64 summary
  positions, a further 2,097,152 entries per head), for the defined
  terms that link across the document.
- Assumption named: interactions beyond the window, other than
  through the summary positions, do not decide the answer. Smallest
  exposing test: a planted long-range link the summary route cannot
  carry, checked before deployment.
- Refused: full attention (fails Question One on the stated budget)
  and a window without summary positions (the stated defined-term
  links would have no route).

## Brief Three - the length is the problem

- Bill: 2,048 squared equals 4,194,304 entries per head at training
  length; 8,192 squared equals 67,108,864 at deployment length, a
  16-fold growth (the square of the 4-fold length growth). The
  stated budget, with a memory-efficient exact implementation, can
  pay it.
- Choice: exact attention kept; positional scheme changed to rotary
  rotations or a distance-penalty bias, both defined at any length
  by construction. Held-out long-sequence testing is required before
  trust: defined at any length is not the same claim as accurate at
  any length.
- Refused: learned positional embeddings, rejected by Question
  Three - they end at position 2,048, exactly where this brief
  lives.

## Brief Four - the saving the task forbids

- Bill: 16,384 squared equals 268,435,456 entries per head, about
  0.54 gigabytes of scores per head.
- Choice: exact attention computed more cheaply - the same scores,
  reorganised so large intermediates are never stored - paid for by
  economies elsewhere in the design, stated in the defence.
- Refused: a window of 1,024 (16,777,216 entries per head, a 16-fold
  cut), rejected by Question Two - it cuts away exactly the distant
  definitions the questions ask about; and linear approximations,
  refused because sharp retrieval to one distant position is the
  task, and an approximation that blurs the match blurs the one
  thing being bought.

## Paper lens - the claim to check first

The claim is head specialisation on your own model: that separate
heads specialise into separate, nameable roles. The smallest
inspection that settles it: train a small model (the Coding
Session's `transformer_from_scratch.py` is the worked example),
average each head's attention weights over held-out inputs, and
count how many distinct retrieval patterns are actually present
before naming any head. On the delayed-copy task both heads
converged to the same retrieval pattern - one pattern bought twice -
so the inspection can return a negative, and a defence that names
heads by hoped-for roles without running it fails the honesty
dimension.

## Rubric

Correctness of reasoning 30; quality of evidence (the bill computed
and shown, the retrieval read from the stated task structure) 30;
honesty (assumptions stated, prices named, the
defined-versus-accurate distinction kept) 20; communication in
research format 20. Pass mark: 70 of 100, no dimension below half.
A defence that quotes a bill it did not compute, hides the
assumption behind a changed computation, or windows Brief Four
without addressing the any-position retrieval its task states,
fails the honesty dimension regardless of its other marks.
