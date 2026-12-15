# MLA 1.01 — Reference solution (open only after attempting exercise.md)

Task 1: k = 9, offsets −4…4, mean of j² = 60/9 ≈ 6.667 = bias; bias² ≈ 44.444; variance 4/9 ≈ 0.444; error vs truth ≈ 44.889; vs new label ≈ 48.889.

Task 2: noise 9 — k=1: 9; k=3: 4/9 + 3 ≈ 3.444; k=5: 4 + 1.8 = 5.8; k=7: 16 + 9/7 ≈ 17.286 → best k = 3. Noise 36 — k=1: 36; k=3: 0.444 + 12 ≈ 12.444; k=5: 4 + 7.2 = 11.2; k=7: 16 + 36/7 ≈ 21.143 → best k = 5. More noise makes variance (σ²/k) the larger term, so less capacity (larger k) pays.

Task 3: n ≥ ln(2·500/0.05)/(2·0.04²) = ln(20000)/0.0032 ≈ 3094.8 → **3,095**. It stops applying once the candidate list is changed after looking at held-out results (adaptive reuse): the class is then no longer fixed before the data.

Task 4 (model answer): averaged uniformly over every possible target function, all learners have the same off-training-set accuracy, so no learner is better everywhere. On families where nearby inputs share labels (smooth targets), copying the nearest neighbour beats chance; the assumption is smoothness, which the uniform average does not grant.
