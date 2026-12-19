#!/usr/bin/env python3
"""MLA 2.01 Coding Session harness: a transformer built from scratch.

Plain NumPy throughout; no deep-learning library is used. One block,
pre-normalisation, two heads, learned positions, causal mask, trained
on the delayed-copy task. The harness audits itself before training:

1. Board check - the attention function, configured with the MLA 2.01
   Whiteboard's selection projections, must reproduce the Whiteboard's
   hand-computed weights and outputs.
2. Line-by-line check - a deliberately naive loop implementation of
   attention must agree with the vectorised form entry by entry.
3. Gradient audit - hand-written gradients are checked against
   centred finite differences on a sample of entries.

Only a build that passes all three audits is trained. Fixed settings
(the teaching model of the Coding Session pack, section 4):
vocabulary 8, sequence length 6, model width 16, two heads of width
8, feed-forward hidden width 32, initialisation Gaussian with
standard deviation 0.3 under seed 20261216, training seed 7,
held-out seed 99, Adam (0.9, 0.999) at learning rate 0.01, full
batch, 400 steps.

Run: python3 transformer_from_scratch.py
"""
import numpy as np

VOCAB = 8
LENGTH = 6
WIDTH = 16
HEADS = 2
HEAD_DIM = WIDTH // HEADS
FF = 32
INIT_SEED = 20261216
TRAIN_SEED = 7
HELDOUT_SEED = 99
N_TRAIN = 256
N_HELDOUT = 128


# ---------------------------------------------------------------- board check
def attention(Q, K, V, mask=None):
    """Vectorised scaled dot-product attention. Q, K, V: (T, d)."""
    d = Q.shape[1]
    scores = Q @ K.T / np.sqrt(d)
    if mask is not None:
        scores = np.where(mask, scores, -1e30)
    scores = scores - scores.max(axis=1, keepdims=True)
    e = np.exp(scores)
    W = e / e.sum(axis=1, keepdims=True)
    return W @ V, W


def attention_loops(Q, K, V, mask=None):
    """The same attention as explicit loops over positions."""
    T, d = Q.shape
    W = np.zeros((T, T))
    for i in range(T):
        row = np.array([Q[i] @ K[j] / np.sqrt(d) for j in range(T)])
        if mask is not None:
            row = np.where(mask[i], row, -1e30)
        row = row - row.max()
        e = np.exp(row)
        W[i] = e / e.sum()
    return W @ V, W


def board_check():
    X = np.array([[1.0, 0.0, 1.0, 0.0],
                  [0.0, 1.0, 0.0, 1.0],
                  [1.0, 1.0, 0.0, 0.0]])
    Q = X[:, :2]
    K = X[:, :2]
    V = X[:, 2:]
    out, W = attention(Q, K, V)
    out_l, W_l = attention_loops(Q, K, V)
    loop_diff = float(np.max(np.abs(W - W_l)))
    exp_W = np.array([[0.401, 0.198, 0.401],
                      [0.198, 0.401, 0.401],
                      [0.248, 0.248, 0.503]])
    exp_out = np.array([[0.401, 0.198],
                        [0.198, 0.401],
                        [0.248, 0.248]])
    assert np.allclose(W, exp_W, atol=2e-3), W
    assert np.allclose(out, exp_out, atol=2e-3), out
    print("BOARD CHECK: PASS")
    print("  weights row 1:", np.round(W[0], 3), " row 3:", np.round(W[2], 3))
    print("  outputs:", np.round(out, 3).tolist())
    print(f"  loop vs vectorised attention, largest difference: {loop_diff}")
    return loop_diff


# ------------------------------------------------------------------- the model
def init_params(rng):
    s = 0.3
    P = {}
    P["tok"] = rng.normal(0, s, (VOCAB, WIDTH))
    P["pos"] = rng.normal(0, s, (LENGTH, WIDTH))
    for name in ["Wq", "Wk", "Wv", "Wo"]:
        P[name] = rng.normal(0, s, (WIDTH, WIDTH))
    P["ln1_g"] = np.ones(WIDTH); P["ln1_b"] = np.zeros(WIDTH)
    P["W1"] = rng.normal(0, s, (WIDTH, FF)); P["b1"] = np.zeros(FF)
    P["W2"] = rng.normal(0, s, (FF, WIDTH)); P["b2"] = np.zeros(WIDTH)
    P["ln2_g"] = np.ones(WIDTH); P["ln2_b"] = np.zeros(WIDTH)
    P["Wr"] = rng.normal(0, s, (WIDTH, VOCAB)); P["br"] = np.zeros(VOCAB)
    return P


def count_params(P):
    groups = {
        "embeddings": ["tok", "pos"],
        "attention projections": ["Wq", "Wk", "Wv", "Wo"],
        "feed-forward": ["W1", "b1", "W2", "b2"],
        "normalisation": ["ln1_g", "ln1_b", "ln2_g", "ln2_b"],
        "readout": ["Wr", "br"],
    }
    total = 0
    for g, names in groups.items():
        n = int(sum(P[k].size for k in names))
        total += n
        print(f"  parameters {g}: {n}")
    print(f"  parameters total: {total}")
    return total


def layernorm(x, g, b):
    mu = x.mean(axis=-1, keepdims=True)
    xc = x - mu
    var = (xc ** 2).mean(axis=-1, keepdims=True)
    inv = 1.0 / np.sqrt(var + 1e-5)
    xhat = xc * inv
    return xhat * g + b, (xhat, inv, g)


def layernorm_backward(dy, cache):
    xhat, inv, g = cache
    D = dy.shape[-1]
    dg = (dy * xhat).sum(axis=tuple(range(dy.ndim - 1)))
    db = dy.sum(axis=tuple(range(dy.ndim - 1)))
    dxhat = dy * g
    dx = inv * (dxhat - dxhat.mean(axis=-1, keepdims=True)
                - xhat * (dxhat * xhat).mean(axis=-1, keepdims=True))
    return dx, dg, db


def forward(P, tokens, use_mask=True, use_pos=True):
    """tokens: (B, T) int. Returns logits (B, T, VOCAB) and a cache."""
    B, T = tokens.shape
    x = P["tok"][tokens] + (P["pos"][:T] if use_pos else 0.0)
    # attention sub-layer (pre-norm)
    h, ln1_cache = layernorm(x, P["ln1_g"], P["ln1_b"])
    Q = h @ P["Wq"]; K = h @ P["Wk"]; V = h @ P["Wv"]
    mask = np.tril(np.ones((T, T), dtype=bool)) if use_mask else None
    heads_out, head_caches = [], []
    for hd in range(HEADS):
        sl = slice(hd * HEAD_DIM, (hd + 1) * HEAD_DIM)
        o, W, acache = attention_head(Q[:, :, sl], K[:, :, sl], V[:, :, sl], mask)
        heads_out.append(o)
        head_caches.append((W, acache))
    att = np.concatenate(heads_out, axis=-1)
    x = x + att @ P["Wo"]
    # feed-forward sub-layer (pre-norm)
    h2, ln2_cache = layernorm(x, P["ln2_g"], P["ln2_b"])
    ff_in = h2 @ P["W1"] + P["b1"]
    ff_act = np.maximum(ff_in, 0.0)
    x = x + ff_act @ P["W2"] + P["b2"]
    logits = x @ P["Wr"] + P["br"]
    cache = (tokens, x, ln1_cache, h, Q, K, V, head_caches, att,
             ln2_cache, h2, ff_in, ff_act)
    return logits, cache


def attention_head(Q, K, V, mask):
    """Batched single-head attention with cache. Q,K,V: (B, T, d)."""
    d = Q.shape[-1]
    scores = Q @ K.transpose(0, 2, 1) / np.sqrt(d)
    if mask is not None:
        scores = np.where(mask, scores, -1e30)
    scores = scores - scores.max(axis=-1, keepdims=True)
    e = np.exp(scores)
    W = e / e.sum(axis=-1, keepdims=True)
    return W @ V, W, (Q, K, V, mask)


def loss_and_grads(P, tokens, targets):
    logits, cache = forward(P, tokens)
    B, T, _ = logits.shape
    z = logits - logits.max(axis=-1, keepdims=True)
    e = np.exp(z)
    probs = e / e.sum(axis=-1, keepdims=True)
    loss = -np.log(probs[np.arange(B)[:, None], np.arange(T)[None, :],
                         targets] + 1e-300).mean()
    dlogits = probs.copy()
    dlogits[np.arange(B)[:, None], np.arange(T)[None, :], targets] -= 1.0
    dlogits /= (B * T)
    G = {k: np.zeros_like(v) for k, v in P.items()}
    (tokens_, x_final, ln1_cache, h, Q, K, V, head_caches, att,
     ln2_cache, h2, ff_in, ff_act) = cache
    G["Wr"] = x_final.reshape(-1, WIDTH).T @ dlogits.reshape(-1, VOCAB)
    G["br"] = dlogits.sum(axis=(0, 1))
    dx = dlogits @ P["Wr"].T
    # feed-forward backward
    G["W2"] = ff_act.reshape(-1, FF).T @ dx.reshape(-1, WIDTH)
    G["b2"] = dx.sum(axis=(0, 1))
    dff = (dx @ P["W2"].T) * (ff_in > 0)
    G["W1"] = h2.reshape(-1, WIDTH).T @ dff.reshape(-1, FF)
    G["b1"] = dff.sum(axis=(0, 1))
    dh2, dg2, db2 = layernorm_backward(dff @ P["W1"].T, ln2_cache)
    G["ln2_g"], G["ln2_b"] = dg2, db2
    dx = dx + dh2
    # attention backward
    datt = dx @ P["Wo"].T
    G["Wo"] = att.reshape(-1, WIDTH).T @ dx.reshape(-1, WIDTH)
    dQ = np.zeros_like(Q); dK = np.zeros_like(K); dV = np.zeros_like(V)
    for hd in range(HEADS):
        sl = slice(hd * HEAD_DIM, (hd + 1) * HEAD_DIM)
        W, (Qh, Kh, Vh, mask) = head_caches[hd]
        do = datt[:, :, sl]
        dWh = do @ Vh.transpose(0, 2, 1)
        dVh = W.transpose(0, 2, 1) @ do
        # softmax backward
        ds = W * (dWh - (dWh * W).sum(axis=-1, keepdims=True))
        if mask is not None:
            ds = np.where(mask, ds, 0.0)
        d = Q.shape[-1] // HEADS
        dQh = ds @ Kh / np.sqrt(d)
        dKh = ds.transpose(0, 2, 1) @ Qh / np.sqrt(d)
        dQ[:, :, sl] = dQh; dK[:, :, sl] = dKh; dV[:, :, sl] = dVh
    G["Wq"] = h.reshape(-1, WIDTH).T @ dQ.reshape(-1, WIDTH)
    G["Wk"] = h.reshape(-1, WIDTH).T @ dK.reshape(-1, WIDTH)
    G["Wv"] = h.reshape(-1, WIDTH).T @ dV.reshape(-1, WIDTH)
    dh = dQ @ P["Wq"].T + dK @ P["Wk"].T + dV @ P["Wv"].T
    dx1, dg1, db1 = layernorm_backward(dh, ln1_cache)
    G["ln1_g"], G["ln1_b"] = dg1, db1
    dx = dx + dx1
    np.add.at(G["tok"], tokens, dx)
    G["pos"][:tokens.shape[1]] += dx.sum(axis=0)
    return float(loss), G


def loss_only(P, tokens, targets):
    logits, _ = forward(P, tokens)
    B, T, _ = logits.shape
    z = logits - logits.max(axis=-1, keepdims=True)
    e = np.exp(z)
    probs = e / e.sum(axis=-1, keepdims=True)
    return float(-np.log(probs[np.arange(B)[:, None],
                               np.arange(T)[None, :], targets] + 1e-300).mean())


def gradient_audit(P, tokens, targets):
    _, G = loss_and_grads(P, tokens, targets)
    rng = np.random.default_rng(4242)
    worst = 0.0
    checked = 0
    for name in ["Wq", "Wk", "Wv", "Wo", "W1", "W2", "tok", "pos",
                 "ln1_g", "Wr"]:
        A = P[name]
        flat = A.ravel()
        gflat = G[name].ravel()
        idx = rng.choice(flat.size, size=min(6, flat.size), replace=False)
        for i in idx:
            orig = flat[i]
            eps = 1e-5
            flat[i] = orig + eps
            lp = loss_only(P, tokens, targets)
            flat[i] = orig - eps
            lm = loss_only(P, tokens, targets)
            flat[i] = orig
            fd = (lp - lm) / (2 * eps)
            worst = max(worst, abs(fd - gflat[i]))
            checked += 1
    print(f"GRADIENT AUDIT: {checked} sampled entries, largest disagreement "
          f"with centred finite differences: {worst:.3e}")
    return worst


# ---------------------------------------------------------------------- task
def make_data(seed, n):
    rng = np.random.default_rng(seed)
    X = rng.integers(0, VOCAB, size=(n, LENGTH))
    Y = X.copy()
    Y[:, 2:] = X[:, :-2]
    return X, Y


def retrieval_accuracy(P, X, Y):
    logits, _ = forward(P, X)
    pred = logits.argmax(axis=-1)
    return float((pred[:, 2:] == Y[:, 2:]).mean())


def head_source_weights(P, X):
    """Mean attention weight each head places on the position two steps
    earlier, averaged over held-out sequences and positions 3..6."""
    B, T = X.shape
    x = P["tok"][X] + P["pos"][:T]
    h, _ = layernorm(x, P["ln1_g"], P["ln1_b"])
    Q = h @ P["Wq"]; K = h @ P["Wk"]
    mask = np.tril(np.ones((T, T), dtype=bool))
    out = []
    for hd in range(HEADS):
        sl = slice(hd * HEAD_DIM, (hd + 1) * HEAD_DIM)
        _, W, _ = attention_head(Q[:, :, sl], K[:, :, sl],
                                 np.zeros_like(Q[:, :, sl]), mask)
        vals = [W[b, t, t - 2] for b in range(B) for t in range(2, T)]
        out.append(float(np.mean(vals)))
    return out


def permutation_test(P, X):
    perm = np.arange(X.shape[1])[::-1]
    base, _ = forward(P, X)
    results = {}
    for label, mk, ps in [("neither mask nor position", False, False),
                          ("mask only", True, False),
                          ("position only", False, True)]:
        out_perm_in, _ = forward(P, X[:, perm], use_mask=mk, use_pos=ps)
        out_ref, _ = forward(P, X, use_mask=mk, use_pos=ps)
        diff = np.max(np.abs(out_perm_in - out_ref[:, perm]))
        results[label] = float(diff)
        print(f"  permutation, {label}: largest difference {diff:.4g}")
    return results


def main():
    print("MLA 2.01 transformer_from_scratch: audits first, training second")
    board_check()
    rng = np.random.default_rng(INIT_SEED)
    P = init_params(rng)
    total = count_params(P)
    assert total == 2520, total
    Xtr, Ytr = make_data(TRAIN_SEED, N_TRAIN)
    Xho, Yho = make_data(HELDOUT_SEED, N_HELDOUT)
    worst = gradient_audit(P, Xtr[:16], Ytr[:16])
    assert worst < 1e-8, worst
    print(f"  held-out retrieval accuracy before training: "
          f"{retrieval_accuracy(P, Xho, Yho):.3f}")
    # Adam, full batch, 400 steps
    m = {k: np.zeros_like(v) for k, v in P.items()}
    v = {k: np.zeros_like(v) for k, v in P.items()}
    marks = {1, 25, 50, 100, 200, 400}
    for step in range(1, 401):
        loss, G = loss_and_grads(P, Xtr, Ytr)
        if step in marks:
            print(f"  loss at step {step}: {loss:.4f}")
        for k in P:
            m[k] = 0.9 * m[k] + 0.1 * G[k]
            v[k] = 0.999 * v[k] + 0.001 * G[k] ** 2
            mh = m[k] / (1 - 0.9 ** step)
            vh = v[k] / (1 - 0.999 ** step)
            P[k] = P[k] - 0.01 * mh / (np.sqrt(vh) + 1e-8)
    print(f"  held-out retrieval accuracy after training: "
          f"{retrieval_accuracy(P, Xho, Yho):.3f}")
    print(f"  training retrieval accuracy after training: "
          f"{retrieval_accuracy(P, Xtr, Ytr):.3f}")
    hw = head_source_weights(P, Xho)
    print(f"  per-head mean weight on the correct source: head 1 "
          f"{hw[0]:.3f}, head 2 {hw[1]:.3f}")
    print("PERMUTATION TEST (trained model, first 32 held-out sequences):")
    permutation_test(P, Xho[:32])
    print("SCORE ENTRIES PER HEAD BY LENGTH:")
    for L in [8, 16, 32, 64, 128]:
        print(f"  length {L}: {L * L}")
    print("DONE")


if __name__ == "__main__":
    main()
