# MLA 1.01 — Exercise (Part 4, Tutorial)

Marked out of 100. **Pass mark: 70 out of 100.** Do the work before opening `reference_solution.md`. Check every number with the companion scripts.

## Task 1 — Extend the table (25 points)
Using the reference setting (f(x) = x², integer inputs, noise variance 4, query x = 0), compute bias, bias squared, variance, expected error against the truth, and expected error against a new noisy label for **k = 9**. Show the offsets you averaged.

## Task 2 — Move the noise (25 points)
Keep everything else fixed but change the noise variance to **9**, then to **36**. For each, find which k among 1, 3, 5 and 7 gives the lowest expected error against the truth, and explain in two sentences why the best k moved.

## Task 3 — Size a test set (25 points)
You will compare a fixed list of **500** candidate models on one held-out set, with losses in [0, 1]. You want every model's held-out score within **ε = 0.04** of its true risk, with probability at least 0.95. Compute the held-out set size the finite-class bound requires, and state the one condition under which the bound no longer applies.

## Task 4 — Name what No Free Lunch forbids (25 points)
In at most 150 words: state what the No Free Lunch result forbids, describe one structured family of problems on which a named learner beats chance, and name the assumption that family carries.

## Redo routing
- Lost points on Task 1 or 2: rewatch MLA 1.01 Part 1 (Learning Session), the decomposition segment and the capacity-knob segment.
- Lost points on Task 3: rewatch MLA 1.01 Part 2 (Whiteboard), the union-bound segment and the reused-test-set trap.
- Lost points on Task 4: rewatch MLA 1.01 Part 2 (Whiteboard), the No Free Lunch segment.
