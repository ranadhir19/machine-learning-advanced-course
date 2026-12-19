#!/usr/bin/env python3
"""MLA 3.01 Coding Session harness: a graph neural network built twice.

Course: Advanced Machine Learning - The Complete Course (MLA 3.01)
Companion repo: https://github.com/ranadhir19/machine-learning-advanced-course

Plain NumPy throughout; no ML library is used, so every gather is
visible. Message passing is built first as an explicit per-node loop
and then in the compact matrix form a library would use, and the two
builds are proved identical before either is believed.

Board check first: on the MLA 3.01 Whiteboard's four-node graph
(edges one-two, one-three, two-three, two-four, three-four), starting
values 8, 2, 4, 0, the mean-with-self-loop gather returns, after one
round, 14/3, 3.5, 3.5, 2, and after two rounds 35/9, 41/12, 41/12, 3.
Both rounds are asserted in code, and the loop and matrix forms are
asserted to differ by 0.0 over both rounds. Nothing trains until
that proof passes.

Dataset: an original synthetic instrument, a fictional composite in
the shape of a citation network, named as such. Seed 20261217; 150
papers, 3 topics of 50, 20 features (topic prototype bands shifted
by 0.65 under unit noise, clipped at zero); edges drawn with
probability 0.06 within topic and 0.012 across, symmetrised. The
realised graph has 289 edges, mean degree 3.85, 4 isolated papers,
and 73.7 percent of edges within topic. Split: stratified random
60 train / 30 validation / 60 test. A random split on a graph is
generous and transductive - test papers sit beside training papers -
so every score here is an instrument score under a stated evaluation,
never a deployment estimate.

Model: convolutional aggregation (self-loop, symmetric degree
scaling), hidden width 16, hand-written gradients, full batch, 300
steps, step size 0.05, weight decay 5e-4, seed 7. The two-layer
model has 387 parameters, counted by the code. A features-only
perceptron on the same width, budget and seed is the floor the
graph must beat.
"""
import numpy as np


def mean_round_loop(adj, x):
    """One mean-with-self-loop round, written node by node."""
    out = np.empty_like(x, dtype=float)
    for i in range(len(x)):
        neighbours = [i] + [j for j in range(len(x)) if adj[i, j] > 0]
        out[i] = float(np.mean([x[j] for j in neighbours]))
    return out


def mean_round_matrix(adj, x):
    """The same gather as one matrix multiplication."""
    a_hat = adj + np.eye(len(x))
    return (a_hat @ x) / a_hat.sum(axis=1)


def board_check():
    adj = np.array([[0, 1, 1, 0], [1, 0, 1, 1],
                    [1, 1, 0, 1], [0, 1, 1, 0]], dtype=float)
    x0 = np.array([8.0, 2.0, 4.0, 0.0])
    expect1 = np.array([14 / 3, 3.5, 3.5, 2.0])
    expect2 = np.array([35 / 9, 41 / 12, 41 / 12, 3.0])
    loop1 = mean_round_loop(adj, x0)
    loop2 = mean_round_loop(adj, loop1)
    mat1 = mean_round_matrix(adj, x0)
    mat2 = mean_round_matrix(adj, mat1)
    assert np.allclose(loop1, expect1) and np.allclose(loop2, expect2)
    assert np.allclose(mat1, expect1) and np.allclose(mat2, expect2)
    diff = float(max(np.max(np.abs(loop1 - mat1)),
                     np.max(np.abs(loop2 - mat2))))
    assert diff == 0.0, diff
    print("board round1", loop1, "expect 4.6667 3.5 3.5 2")
    print("board round2", loop2, "expect 3.8889 3.4167 3.4167 3")
    print("loop-vs-matrix largest difference: %.1f" % diff)
    print("board check PASS: both Whiteboard rounds reproduced exactly")
    return diff


def build_dataset():
    rng = np.random.default_rng(20261217)
    n, c, d = 150, 3, 20
    labels = np.repeat(np.arange(c), n // c)
    rng.shuffle(labels)
    proto = rng.normal(0, 0.4, (c, d))
    proto[0, 0:7] += 0.65
    proto[1, 7:14] += 0.65
    proto[2, 13:20] += 0.65
    x = np.maximum(rng.normal(0, 1.0, (n, d)) + proto[labels], 0)
    prob = np.where(labels[:, None] == labels[None, :], 0.06, 0.012)
    mask = (rng.random((n, n)) < prob) & (np.triu(np.ones((n, n)), 1) > 0)
    adj = (mask | mask.T).astype(float)
    idx_by_c = [np.where(labels == c)[0] for c in range(c)]
    train, val, test = [], [], []
    for ix in idx_by_c:
        ix = ix.copy()
        rng.shuffle(ix)
        train += list(ix[:20])
        val += list(ix[20:30])
        test += list(ix[30:50])
    return (x, labels, adj, np.array(train), np.array(val),
            np.array(test), rng)


def softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def main():
    board_check()
    x, labels, adj, train, val, test, _ = build_dataset()
    n, d, c = 150, 20, 3
    edges = int(adj.sum() // 2)
    deg = adj.sum(axis=1)
    same = float((adj * (labels[:, None] == labels[None, :])).sum()
                 / adj.sum())
    print(f"graph: N={n} edges={edges} mean_degree={deg.mean():.2f} "
          f"isolated={int((deg == 0).sum())}")
    print(f"edge homophily (share of edges within same topic): {same:.3f}")
    assert edges == 289 and int((deg == 0).sum()) == 4
    assert abs(same - 0.737) < 0.001
    assert len(train) == 60 and len(val) == 30 and len(test) == 60

    a_hat = adj + np.eye(n)
    dinv = 1.0 / np.sqrt(a_hat.sum(axis=1))
    s_mat = a_hat * dinv[:, None] * dinv[None, :]
    y = np.eye(c)[labels]

    def train_gcn(layers, steps=300, lr=0.05, wd=5e-4, seed=7, hidden=16):
        r = np.random.default_rng(seed)
        if layers == 1:
            dims = [d, c]
        else:
            dims = [d] + [hidden] * (layers - 1) + [c]
        ws, bs = [], []
        for i in range(layers):
            ws.append(r.normal(0, np.sqrt(2.0 / dims[i]),
                               (dims[i], dims[i + 1])))
            bs.append(np.zeros(dims[i + 1]))
        probs = None
        for _step in range(steps):
            hs = [x]
            acts = []
            h = x
            for i in range(layers):
                z = s_mat @ h @ ws[i] + bs[i]
                h = softmax(z) if i == layers - 1 else np.maximum(z, 0)
                acts.append(z)
                hs.append(h)
            probs = hs[-1]
            dz = probs.copy()
            dz[train] = (probs[train] - y[train]) / len(train)
            dz[val] = 0
            dz[test] = 0
            for i in reversed(range(layers)):
                h_in = hs[i]
                gw = (s_mat @ h_in).T @ dz + wd * ws[i]
                gb = dz.sum(axis=0)
                dh = s_mat.T @ (dz @ ws[i].T)
                ws[i] -= lr * gw
                bs[i] -= lr * gb
                if i > 0:
                    dz = dh * (acts[i - 1] > 0)
        acc = lambda ix: float((probs[ix].argmax(1) == labels[ix]).mean())
        return acc(train), acc(val), acc(test)

    def train_mlp(steps=300, lr=0.05, wd=5e-4, seed=7, hidden=16):
        r = np.random.default_rng(seed)
        w1 = r.normal(0, np.sqrt(2.0 / d), (d, hidden))
        b1 = np.zeros(hidden)
        w2 = r.normal(0, np.sqrt(2.0 / hidden), (hidden, c))
        b2 = np.zeros(c)
        probs = None
        for _step in range(steps):
            h = np.maximum(x @ w1 + b1, 0)
            probs = softmax(h @ w2 + b2)
            dz = np.zeros_like(probs)
            dz[train] = (probs[train] - y[train]) / len(train)
            gw2 = h.T @ dz + wd * w2
            gb2 = dz.sum(0)
            dh = (dz @ w2.T) * (x @ w1 + b1 > 0)
            gw1 = x.T @ dh + wd * w1
            gb1 = dh.sum(0)
            w1 -= lr * gw1
            b1 -= lr * gb1
            w2 -= lr * gw2
            b2 -= lr * gb2
        h = np.maximum(x @ w1 + b1, 0)
        probs = softmax(h @ w2 + b2)
        acc = lambda ix: float((probs[ix].argmax(1) == labels[ix]).mean())
        return acc(train), acc(val), acc(test)

    mlp = train_mlp()
    print("MLP (features only): train/val/test",
          [round(v, 3) for v in mlp])
    assert round(mlp[2], 3) == 0.683 and round(mlp[1], 3) == 0.767
    expected_test = {1: 0.750, 2: 0.867, 3: 0.850, 4: 0.783, 6: 0.783}
    for layers in (1, 2, 3, 4, 6):
        tr, va, te = train_gcn(layers)
        print(f"GCN layers={layers}: train/val/test",
              round(tr, 3), round(va, 3), round(te, 3))
        assert round(te, 3) == expected_test[layers], (layers, te)
        if layers == 2:
            assert round(va, 3) == 0.867

    h = x.copy()
    base = np.mean(np.std(h, axis=0))
    print("feature spread (mean per-dim std) by propagation rounds:")
    expected_spread = {1: 0.533, 2: 0.408, 3: 0.346, 6: 0.265}
    for rounds in range(0, 7):
        if rounds > 0:
            h = s_mat @ h
        ratio = float(np.mean(np.std(h, axis=0)) / base)
        print(f"  rounds={rounds}: {np.mean(np.std(h, axis=0)):.4f} "
              f"ratio_vs_0={ratio:.3f}")
        if rounds in expected_spread:
            assert round(ratio, 3) == expected_spread[rounds], (rounds, ratio)

    params = d * 16 + 16 + 16 * c + c
    print("params 2-layer GCN:", params)
    assert params == 387

    n0 = int(train[0])
    frontier = {n0}
    seen = {n0}
    counts = []
    for _hop in range(3):
        nxt = set()
        for u in frontier:
            nxt |= set(np.where(adj[u] > 0)[0])
        nxt -= seen
        seen |= nxt
        frontier = nxt
        counts.append(len(seen))
    print("cumulative nodes reached from one train node by hop 1,2,3:",
          counts)
    assert counts == [5, 24, 71]
    print("all measured figures match the MLA 3.01 Coding Session pack")
    print("done")


if __name__ == "__main__":
    main()
