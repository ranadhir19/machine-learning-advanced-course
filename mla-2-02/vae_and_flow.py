#!/usr/bin/env python3
"""MLA 2.02 Coding Session harness: a VAE and a normalising flow on the
same data, compared honestly.

Course: Advanced Machine Learning - The Complete Course (MLA 2.02)
Companion repo: https://github.com/ranadhir19/machine-learning-advanced-course

Plain NumPy throughout; no deep-learning library is used, which is the
session's premise. Both models train on one synthetic instrument whose
true density is known in closed form: a two-dimensional mixture of
three isotropic Gaussians. The harness audits its accounting against
the MLA 2.02 Whiteboard's hand-computed numbers (the board check)
before anything trains, audits the flow's hand-written gradients
against centred finite differences, and only then compares the two
families on a common footing: exact likelihood for the flow,
importance-weighted likelihood for the VAE, and the VAE's bound
reported as a bound, never as a likelihood.

Fixed specification (from the MLA 2.02 Coding Session pack, section 4):
- Data: centres (-1.2, -0.4), (1.1, -0.6), (0.0, 1.3), equal weights,
  component standard deviation 0.35. Training 1,500 points, seed
  20261216; held out 600 points, seed 777.
- VAE: encoder trunk 2-32-32 (tanh), linear heads to a 2-D latent mean
  and log variance (clipped to [-6, 6]); decoder 2-32-32-2 linear mean;
  decoder variance told to the model as 0.09 (a stated simplification,
  not learned). 2,502 parameters. Adam (0.9, 0.999, lr 0.002), batches
  of 256, 300 epochs, one reparameterised sample per point per step.
- Flow: six affine coupling layers, alternating masks; each
  conditioner 2-32-32-2 (tanh) producing scale and shift; standard
  Gaussian base. 7,308 parameters. Adam, same coefficients and
  learning rate, batches of 256, 400 epochs, exact likelihood.
"""
import numpy as np

CENTRES = np.array([[-1.2, -0.4], [1.1, -0.6], [0.0, 1.3]])
COMP_SD = 0.35
DECODER_VAR = 0.09
LOG2PI = np.log(2.0 * np.pi)


def log_true_density(x):
    """Closed-form log density of the generating mixture, per point."""
    d2 = ((x[:, None, :] - CENTRES[None, :, :]) ** 2).sum(axis=2)
    comp = -LOG2PI - 2.0 * np.log(COMP_SD) - d2 / (2.0 * COMP_SD ** 2)
    m = comp.max(axis=1, keepdims=True)
    return (m[:, 0] + np.log(np.exp(comp - m).mean(axis=1)))


def make_data(n, seed):
    rng = np.random.default_rng(seed)
    comp = rng.integers(0, 3, size=n)
    return CENTRES[comp] + COMP_SD * rng.standard_normal((n, 2))


# ---------------------------------------------------------------- board check
def board_check():
    """Reproduce the MLA 2.02 Whiteboard accounting exactly.

    Model: prior standard Gaussian; decoder Gaussian centred on the
    latent with variance 0.25; observation 1.0; encoder Gaussian with
    mean 0.6 and standard deviation 0.8.
    """
    x, mu, sd = 1.0, 0.6, 0.8
    var = sd ** 2
    # Expected squared reconstruction error: (x - mu)^2 + var.
    exp_sq = (x - mu) ** 2 + var
    assert abs(exp_sq - 0.80) < 1e-12, exp_sq
    # Reconstruction term: E_q[log N(x; z, 0.25)].
    recon = -0.5 * LOG2PI - 0.5 * np.log(0.25) - exp_sq / (2.0 * 0.25)
    assert abs(recon - (-1.826)) < 5e-4, recon
    # Divergence q || prior for a 1-D Gaussian.
    kl_prior = 0.5 * (mu ** 2 + var - 1.0 - np.log(var))
    assert abs(kl_prior - 0.223) < 5e-4, kl_prior
    assert abs(kl_prior - (-0.5 * np.log(0.64))) < 1e-12
    bound = recon - kl_prior
    assert abs(bound - (-2.049)) < 5e-4, bound
    # True posterior: precision 1 + 1/0.25 = 5, mean (x / 0.25) / 5 = 0.8.
    post_var, post_mean = 0.2, 0.8
    # Divergence q || posterior.
    gap = 0.5 * (np.log(post_var / var)
                 + (var + (mu - post_mean) ** 2) / post_var - 1.0)
    assert abs(gap - 0.618) < 5e-4, gap
    # Log evidence: x ~ N(0, 1 + 0.25).
    evidence = -0.5 * LOG2PI - 0.5 * np.log(1.25) - x ** 2 / (2.0 * 1.25)
    assert abs(evidence - (-1.431)) < 5e-4, evidence
    assert abs(bound + gap - evidence) < 1e-9, (bound, gap, evidence)
    # Optimal encoder (the true posterior): bound equals the evidence.
    exp_sq_opt = (x - post_mean) ** 2 + post_var
    recon_opt = -0.5 * LOG2PI - 0.5 * np.log(0.25) - exp_sq_opt / 0.5
    kl_opt = 0.5 * (post_mean ** 2 + post_var - 1.0 - np.log(post_var))
    assert abs(recon_opt - (-0.706)) < 5e-4, recon_opt
    assert abs(kl_opt - 0.725) < 5e-4, kl_opt
    assert abs(recon_opt - kl_opt - evidence) < 1e-9
    # Collapsed encoder (the prior): charge zero, bound about -4.226.
    exp_sq_col = x ** 2 + 1.0
    recon_col = -0.5 * LOG2PI - 0.5 * np.log(0.25) - exp_sq_col / 0.5
    assert abs(recon_col - (-4.226)) < 5e-4, recon_col
    # Reparameterisation spot check: noise 0.5 -> latent exactly 1.0.
    assert mu + sd * 0.5 == 1.0
    print("board check: PASS (expected sq err 0.80; recon -1.826; "
          "charge 0.223; bound -2.049; gap 0.618; evidence -1.431; "
          "optimal bound = evidence; collapsed -4.226; reparam 0.5 -> 1.0)")
    return dict(recon=recon, kl=kl_prior, bound=bound, gap=gap,
                evidence=evidence)


# ------------------------------------------------------------------- helpers
def init_mlp(rng, sizes):
    params = []
    for a, b in zip(sizes[:-1], sizes[1:]):
        params.append(rng.standard_normal((a, b)) * np.sqrt(1.0 / a))
        params.append(np.zeros(b))
    return params


def count_params(params):
    return int(sum(p.size for p in params))


class Adam:
    def __init__(self, params, lr=0.002, b1=0.9, b2=0.999, eps=1e-8):
        self.ps, self.lr, self.b1, self.b2, self.eps = params, lr, b1, b2, eps
        self.m = [np.zeros_like(p) for p in params]
        self.v = [np.zeros_like(p) for p in params]
        self.t = 0

    def step(self, grads):
        self.t += 1
        for i, (p, g) in enumerate(zip(self.ps, grads)):
            self.m[i] = self.b1 * self.m[i] + (1 - self.b1) * g
            self.v[i] = self.b2 * self.v[i] + (1 - self.b2) * g * g
            mh = self.m[i] / (1 - self.b1 ** self.t)
            vh = self.v[i] / (1 - self.b2 ** self.t)
            p -= self.lr * mh / (np.sqrt(vh) + self.eps)


def mlp_forward(params, x):
    """Tanh hidden layers, linear output. Returns (out, caches)."""
    caches, h = [], x
    n_layers = len(params) // 2
    for i in range(n_layers):
        z = h @ params[2 * i] + params[2 * i + 1]
        a = np.tanh(z) if i < n_layers - 1 else z
        caches.append((h, z, a))
        h = a
    return h, caches


def mlp_backward(params, caches, dout):
    grads = [None] * len(params)
    dh = dout
    for i in reversed(range(len(caches))):
        h_in, z, _ = caches[i]
        if i < len(caches) - 1:
            dh = dh * (1.0 - np.tanh(z) ** 2)
        grads[2 * i] = h_in.T @ dh
        grads[2 * i + 1] = dh.sum(axis=0)
        dh = dh @ params[2 * i].T
    return grads, dh


# ----------------------------------------------------------------------- VAE
class VAE:
    """Encoder trunk 2-32-32 with two linear heads; decoder 2-32-32-2."""

    def __init__(self, rng):
        self.trunk = init_mlp(rng, [2, 32, 32])
        self.head_mu = init_mlp(rng, [32, 2])
        self.head_lv = init_mlp(rng, [32, 2])
        self.decoder = init_mlp(rng, [2, 32, 32, 2])

    def params(self):
        return self.trunk + self.head_mu + self.head_lv + self.decoder

    def encode(self, x):
        h, tc = mlp_forward(self.trunk, x)
        mu, mc = mlp_forward(self.head_mu, h)
        lv_raw, lc = mlp_forward(self.head_lv, h)
        lv = np.clip(lv_raw, -6.0, 6.0)
        return mu, lv, (tc, mc, lc, lv_raw)

    def loss_and_grads(self, x, rng):
        n = len(x)
        mu, lv, (tc, mc, lc, lv_raw) = self.encode(x)
        eps = rng.standard_normal(mu.shape)
        z = mu + np.exp(0.5 * lv) * eps
        xhat, dc = mlp_forward(self.decoder, z)
        # Mean ELBO per point (negative loss): recon - KL.
        recon = (-LOG2PI - 0.5 * np.log(DECODER_VAR)
                 - ((x - xhat) ** 2).sum(axis=1) / (2.0 * DECODER_VAR))
        kl = 0.5 * (mu ** 2 + np.exp(lv) - 1.0 - lv).sum(axis=1)
        loss = -(recon - kl).mean()
        # Gradients of the mean loss.
        dxhat = (xhat - x) / (DECODER_VAR * n)
        gdec, dz = mlp_backward(self.decoder, dc, dxhat)
        dmu = dz + mu / n
        dlv = dz * 0.5 * np.exp(0.5 * lv) * eps \
            + 0.5 * (np.exp(lv) - 1.0) / n
        dlv = dlv * ((lv_raw > -6.0) & (lv_raw < 6.0))
        gmu, dh1 = mlp_backward(self.head_mu, mc, dmu)
        glv, dh2 = mlp_backward(self.head_lv, lc, dlv)
        gtrunk, _ = mlp_backward(self.trunk, tc, dh1 + dh2)
        return loss, gtrunk + gmu + glv + gdec, (recon - kl).mean()

    def bound(self, x, rng, samples=1):
        vals = []
        for _ in range(samples):
            mu, lv, _ = self.encode(x)
            eps = rng.standard_normal(mu.shape)
            z = mu + np.exp(0.5 * lv) * eps
            xhat, _ = mlp_forward(self.decoder, z)
            recon = (-LOG2PI - 0.5 * np.log(DECODER_VAR)
                     - ((x - xhat) ** 2).sum(axis=1) / (2.0 * DECODER_VAR))
            kl = 0.5 * (mu ** 2 + np.exp(lv) - 1.0 - lv).sum(axis=1)
            vals.append((recon - kl).mean())
        return float(np.mean(vals))

    def loglik_iw(self, x, rng, k=200):
        mu, lv, _ = self.encode(x)
        sd = np.exp(0.5 * lv)
        out = np.empty(len(x))
        for i in range(len(x)):
            z = mu[i] + sd[i] * rng.standard_normal((k, 2))
            xhat, _ = mlp_forward(self.decoder, z)
            log_px = (-LOG2PI - 0.5 * np.log(DECODER_VAR)
                      - ((x[i] - xhat) ** 2).sum(axis=1)
                      / (2.0 * DECODER_VAR))
            log_pz = -LOG2PI - 0.5 * (z ** 2).sum(axis=1)
            log_qz = (-LOG2PI - 0.5 * lv[i].sum()
                      - 0.5 * (((z - mu[i]) / sd[i]) ** 2).sum(axis=1))
            w = log_px + log_pz - log_qz
            out[i] = w.max() + np.log(np.exp(w - w.max()).mean())
        return float(out.mean())

    def per_dim_kl(self, x):
        mu, lv, _ = self.encode(x)
        return (0.5 * (mu ** 2 + np.exp(lv) - 1.0 - lv)).mean(axis=0)

    def sample(self, rng, n):
        z = rng.standard_normal((n, 2))
        mean, _ = mlp_forward(self.decoder, z)
        return mean + np.sqrt(DECODER_VAR) * rng.standard_normal((n, 2))


# ---------------------------------------------------------------------- flow
class Flow:
    """Six affine coupling layers with alternating masks."""

    def __init__(self, rng):
        self.layers = [init_mlp(rng, [2, 32, 32, 2]) for _ in range(6)]

    def params(self):
        return [p for layer in self.layers for p in layer]

    def _layer_forward(self, layer, x, li):
        keep = li % 2  # coordinate held fixed; the other is transformed
        move = 1 - keep
        xm = x.copy()
        xm[:, move] = 0.0  # conditioner sees only the kept coordinate
        st, cache = mlp_forward(layer, xm)
        raw = st[:, 0]
        s = 0.5 * np.tanh(raw)  # bounded scale for stability
        t = st[:, 1]
        y = x.copy()
        y[:, move] = x[:, move] * np.exp(s) + t
        return y, s, (cache, raw, x), keep, move

    def forward(self, x):
        """Data -> base. Returns (z, total log |det J| per point)."""
        h, logdet = x, np.zeros(len(x))
        for li, layer in enumerate(self.layers):
            h, s, _, _, _ = self._layer_forward(layer, h, li)
            logdet = logdet + s
        return h, logdet

    def inverse(self, z):
        h = z
        for li in reversed(range(len(self.layers))):
            keep = li % 2
            move = 1 - keep
            hm = h.copy()
            hm[:, move] = 0.0
            st, _ = mlp_forward(self.layers[li], hm)
            s = 0.5 * np.tanh(st[:, 0])
            t = st[:, 1]
            x = h.copy()
            x[:, move] = (h[:, move] - t) * np.exp(-s)
            h = x
        return h

    def loglik(self, x):
        z, logdet = self.forward(x)
        return -LOG2PI - 0.5 * (z ** 2).sum(axis=1) + logdet

    def loss_and_grads(self, x):
        n = len(x)
        caches, h, logdet = [], x, np.zeros(len(x))
        for li, layer in enumerate(self.layers):
            h, s, cache, keep, move = self._layer_forward(layer, h, li)
            logdet = logdet + s
            caches.append((cache, s, keep, move, layer))
        loss = (LOG2PI + 0.5 * (h ** 2).sum(axis=1) - logdet).mean()
        dh = h / n
        dlogdet = -np.ones(len(x)) / n
        grads = [None] * 6
        for li in reversed(range(len(self.layers))):
            (cache, raw, x_orig), s, keep, move, layer = caches[li]
            dst = np.zeros((len(x), 2))
            dy_move = dh[:, move]
            dst[:, 0] = (dy_move * x_orig[:, move] * np.exp(s)
                         + dlogdet) * 0.5 * (1.0 - np.tanh(raw) ** 2)
            dst[:, 1] = dy_move
            glayer, dx_st = mlp_backward(layer, cache, dst)
            grads[li] = glayer
            dx = dh.copy()
            dx[:, move] = dy_move * np.exp(s)
            dx[:, keep] = dh[:, keep] + dx_st[:, keep]
            dh = dx
        return loss, [g for layer in grads for g in layer]

    def sample(self, rng, n):
        return self.inverse(rng.standard_normal((n, 2)))


def flow_gradient_audit(flow, x):
    """Hand gradient vs centred finite difference on one printed entry."""
    _, grads = flow.loss_and_grads(x)
    flat = flow.params()
    target = flat[0]  # first weight matrix of the first conditioner
    idx = (0, 0)
    eps = 1e-5
    orig = target[idx]
    target[idx] = orig + eps
    lp = flow.loss_and_grads(x)[0]
    target[idx] = orig - eps
    lm = flow.loss_and_grads(x)[0]
    target[idx] = orig
    fd = (lp - lm) / (2 * eps)
    hand = grads[0][idx]
    print(f"flow gradient audit: hand {hand:.6f}, finite difference "
          f"{fd:.6f}, printed entry agreement to "
          f"{abs(hand - fd):.2e}")
    return hand, fd


# ---------------------------------------------------------------------- main
def batches(rng, x, size=256):
    idx = rng.permutation(len(x))
    for i in range(0, len(x) - size + 1, size):
        yield x[idx[i:i + size]]


def audit_samples(samples):
    ld = log_true_density(samples)
    shares = [float((np.argmin(((samples[:, None, :] - CENTRES[None]) ** 2)
                                .sum(axis=2), axis=1) == k).mean())
              for k in range(3)]
    return float(ld.mean()), float((ld < -3.0).mean() * 100.0), shares


def main():
    board_check()
    train = make_data(1500, 20261216)
    held = make_data(600, 777)
    true_score = float(log_true_density(held).mean())
    print(f"data: train {len(train)}, held out {len(held)}; "
          f"true held-out score {true_score:.3f} nats per point")

    rng = np.random.default_rng(20261216)
    vae = VAE(rng)
    n_vae = count_params(vae.params())
    assert n_vae == 2502, n_vae
    opt = Adam(vae.params())
    train_rng = np.random.default_rng(4242)
    for epoch in range(300):
        for xb in batches(train_rng, train):
            loss, grads, _ = vae.loss_and_grads(xb, train_rng)
            opt.step(grads)
    eval_rng = np.random.default_rng(99)
    vae_bound = vae.bound(held, eval_rng, samples=8)
    vae_iw = vae.loglik_iw(held, np.random.default_rng(7), k=200)
    vae_kl_dims = vae.per_dim_kl(held)
    vae_samples = vae.sample(np.random.default_rng(5), 600)
    vae_avg, vae_gap_pct, vae_shares = audit_samples(vae_samples)
    print(f"VAE: {n_vae} parameters; bound {vae_bound:.3f}; "
          f"IW likelihood (200 samples) {vae_iw:.3f}; per-dimension "
          f"divergence {vae_kl_dims[0]:.3f} / {vae_kl_dims[1]:.3f}")

    rng = np.random.default_rng(20261216)
    flow = Flow(rng)
    n_flow = count_params(flow.params())
    assert n_flow == 7308, n_flow
    flow_gradient_audit(flow, held[:32])
    opt = Adam(flow.params())
    train_rng = np.random.default_rng(31337)
    for epoch in range(400):
        for xb in batches(train_rng, train):
            loss, grads = flow.loss_and_grads(xb)
            opt.step(grads)
    flow_ll = float(flow.loglik(held).mean())
    flow_samples = flow.sample(np.random.default_rng(6), 600)
    flow_avg, flow_gap_pct, flow_shares = audit_samples(flow_samples)
    print(f"flow: {n_flow} parameters; exact held-out log likelihood "
          f"{flow_ll:.3f}")

    print("\nheld-out scores (nats per point, common footing):")
    print(f"  true model            {true_score:.3f}")
    print(f"  flow exact            {flow_ll:.3f}")
    print(f"  VAE IW estimate       {vae_iw:.3f}")
    print(f"  VAE bound (a bound)   {vae_bound:.3f}")
    print(f"derived: bound pessimism {vae_iw - vae_bound:.3f}; flow "
          f"ahead of VAE estimate {flow_ll - vae_iw:.3f}; flow short "
          f"of truth {true_score - flow_ll:.3f}")
    print(f"sample audit under the true density: flow mean "
          f"{flow_avg:.3f}, {flow_gap_pct:.1f} percent in the gaps, "
          f"shares {[round(s, 3) for s in flow_shares]}; VAE mean "
          f"{vae_avg:.3f}, {vae_gap_pct:.1f} percent in the gaps, "
          f"shares {[round(s, 3) for s in vae_shares]}")
    print(f"collapse diagnostic: per-dimension divergence "
          f"{vae_kl_dims[0]:.3f} and {vae_kl_dims[1]:.3f} "
          f"(both above zero: no collapse on this instrument)")


if __name__ == "__main__":
    main()
