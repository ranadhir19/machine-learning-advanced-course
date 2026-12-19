#!/usr/bin/env python3
"""Capstone 2 walkthrough harness: a teaching-scale VAE and its ablations.

Plain-NumPy variational autoencoder (encoder and decoder with one
hidden layer of sixteen units; decoder variance told at 0.09 as a
stated simplification) on the MLA 2.02 mixture instrument: three
Gaussian components, standard deviation 0.35, 1,500 training points
under seed 20261216, 600 held out under seed 777, true density
computable in closed form.

Four runs, each trained for 800 full-batch steps:
  full build        latent 2, divergence-charge weight 1
  ablation 1        charge removed (weight 0)
  ablation 2        charge weight 4
  ablation 3        latent dimension halved to 1

Held-out scores are per point over 600 points; the likelihood is
estimated by importance weighting with 200 samples per point. A
sample is in a low-density gap when its true log density is below -3.
The ablation table printed at the end is asserted against the
Capstone 2 pack's measured table before the harness reports success:
with the charge removed the training objective is not a bound, so no
bound is quoted for that run.
"""
import numpy as np

rng = np.random.default_rng(20261216)
centres = np.array([[-1.2, -0.4], [1.1, -0.6], [0.0, 1.3]])
sd = 0.35


def sample(n, r):
    idx = r.integers(0, 3, n)
    return centres[idx] + r.normal(0, sd, (n, 2)), idx


X, _ = sample(1500, rng)
rngt = np.random.default_rng(777)
Xt, _ = sample(600, rngt)


def log_true(x):
    d = x[:, None, :] - centres[None, :, :]
    ll = -0.5 * np.sum(d ** 2, axis=2) / sd ** 2 - np.log(2 * np.pi * sd ** 2)
    m = ll.max(axis=1)
    return m + np.log(np.exp(ll - m[:, None]).mean(axis=1))


def train(latent=2, beta=1.0, steps=800, seed=1, lr=0.01):
    r = np.random.default_rng(seed)

    def init(a, b):
        return r.normal(0, np.sqrt(2 / (a + b)), (a, b))

    W1 = init(2, 16); b1 = np.zeros(16)
    Wm = init(16, latent); bm = np.zeros(latent)
    Wv = init(16, latent); bv = np.zeros(latent)
    W2 = init(latent, 16); b2 = np.zeros(16)
    W3 = init(16, 2); b3 = np.zeros(2)
    params = [W1, b1, Wm, bm, Wv, bv, W2, b2, W3, b3]
    ms = [np.zeros_like(p) for p in params]
    vs = [np.zeros_like(p) for p in params]
    dec_var = 0.09
    for step in range(1, steps + 1):
        eps = r.normal(0, 1, (len(X), latent))
        h = np.tanh(X @ W1 + b1)
        mu = h @ Wm + bm
        lv = np.clip(h @ Wv + bv, -6, 6)
        std = np.exp(0.5 * lv)
        z = mu + std * eps
        h2 = np.tanh(z @ W2 + b2)
        out = h2 @ W3 + b3
        resid = X - out
        dout = -(resid / dec_var) / len(X)
        gW3 = h2.T @ dout; gb3 = dout.sum(0)
        dh2 = (dout @ W3.T) * (1 - h2 ** 2)
        gW2 = z.T @ dh2; gb2 = dh2.sum(0)
        dz = dh2 @ W2.T
        dmu_kl = beta * mu / len(X)
        dlv_kl = beta * 0.5 * (np.exp(lv) - 1) / len(X)
        dmu = dz + dmu_kl
        dlv = dz * (0.5 * std * eps) + dlv_kl
        gWm = h.T @ dmu; gbm = dmu.sum(0)
        gWv = h.T @ dlv; gbv = dlv.sum(0)
        dh = (dmu @ Wm.T + dlv @ Wv.T) * (1 - h ** 2)
        gW1 = X.T @ dh; gb1 = dh.sum(0)
        grads = [gW1, gb1, gWm, gbm, gWv, gbv, gW2, gb2, gW3, gb3]
        for i in range(len(params)):
            ms[i] = 0.9 * ms[i] + 0.1 * grads[i]
            vs[i] = 0.999 * vs[i] + 0.001 * grads[i] ** 2
            mh = ms[i] / (1 - 0.9 ** step)
            vh = vs[i] / (1 - 0.999 ** step)
            params[i] -= lr * mh / (np.sqrt(vh) + 1e-8)
        W1, b1, Wm, bm, Wv, bv, W2, b2, W3, b3 = params

    def encode(x):
        h = np.tanh(x @ W1 + b1)
        return h @ Wm + bm, np.clip(h @ Wv + bv, -6, 6)

    def decode(z):
        return np.tanh(z @ W2 + b2) @ W3 + b3

    mu, lv = encode(Xt)
    std = np.exp(0.5 * lv)
    kl = -0.5 * np.sum(1 + lv - mu ** 2 - np.exp(lv), axis=1)
    re = np.random.default_rng(99)
    eps1 = re.normal(0, 1, (len(Xt), latent))
    z1 = mu + std * eps1
    out1 = decode(z1)
    recon1 = -0.5 * np.sum((Xt - out1) ** 2 / dec_var
                           + np.log(2 * np.pi * dec_var), axis=1)
    bound = float((recon1 - beta * kl).mean()) if beta != 1 else float((recon1 - kl).mean())
    S = 200
    eps = re.normal(0, 1, (S, len(Xt), latent))
    z = mu[None] + std[None] * eps
    out = decode(z.reshape(-1, latent)).reshape(S, len(Xt), 2)
    logpx = -0.5 * np.sum((Xt[None] - out) ** 2 / dec_var
                          + np.log(2 * np.pi * dec_var), axis=2)
    logpz = -0.5 * np.sum(z ** 2 + np.log(2 * np.pi), axis=2)
    logq = -0.5 * np.sum(((z - mu[None]) / std[None]) ** 2
                         + np.log(2 * np.pi) + lv[None], axis=2)
    lw = logpx + logpz - logq
    mx = lw.max(0)
    iw = float((mx + np.log(np.exp(lw - mx).mean(0))).mean())
    zs = re.normal(0, 1, (600, latent))
    samp = decode(zs)
    lt = log_true(samp)
    per_dim_kl = (-0.5 * (1 + lv - mu ** 2 - np.exp(lv))).mean(0)
    return dict(bound=bound, iw=iw, low=float((lt < -3).mean() * 100),
                sample_score=float(lt.mean()),
                per_dim_kl=[float(v) for v in per_dim_kl],
                params=int(sum(p.size for p in params)))


# Pack table (Capstone 2 pack section 5): bound, importance-weighted,
# gap share percent, mean sample score, per-dimension divergences.
EXPECTED = {
    "full": (-2.419, -2.205, 34.0, -2.564, (0.957, 1.005), 198),
    "no_charge": (None, -4.239, 62.0, -4.737, (2.862, 2.940), 198),
    "charge_x4": (-6.411, -2.155, 24.2, -2.046, (0.625, 0.397), 198),
    "latent_1": (-2.303, -2.105, 15.7, -1.738, (1.595,), 148),
}


def main():
    print("true held-out mean log density: %.3f" % log_true(Xt).mean())
    runs = {
        "full": train(),
        "no_charge": train(beta=0.0),
        "charge_x4": train(beta=4.0),
        "latent_1": train(latent=1),
    }
    for name, res in runs.items():
        bound = "not a bound" if name == "no_charge" else "%.3f" % res["bound"]
        print("%-10s bound %s  IW %.3f  gap %.1f%%  sample %.3f  KL/dim %s  params %d"
              % (name, bound, res["iw"], res["low"], res["sample_score"],
                 ["%.3f" % v for v in res["per_dim_kl"]], res["params"]))
    for name, (bound, iw, low, score, kls, params) in EXPECTED.items():
        res = runs[name]
        assert res["params"] == params, (name, res["params"])
        if bound is not None:
            assert abs(res["bound"] - bound) < 0.01, (name, res["bound"])
        assert abs(res["iw"] - iw) < 0.01, (name, res["iw"])
        assert abs(res["low"] - low) < 0.5, (name, res["low"])
        assert abs(res["sample_score"] - score) < 0.01, (name, res["sample_score"])
        for got, want in zip(res["per_dim_kl"], kls):
            assert abs(got - want) < 0.01, (name, got, want)
    print("ablation table matches the Capstone 2 pack at every figure")


if __name__ == "__main__":
    main()
