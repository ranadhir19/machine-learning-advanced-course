#!/usr/bin/env python3
"""MLA 2.03 Coding Session harness: a small GAN and a small diffusion
model on the same data, failures exhibited.

Course: Advanced Machine Learning - The Complete Course (MLA 2.03)
Companion repo: https://github.com/ranadhir19/machine-learning-advanced-course

Plain NumPy throughout; no deep-learning library is used, which is the
session's premise. Both models train on the MLA 2.02 synthetic
instrument whose true density is known in closed form: a
two-dimensional mixture of three isotropic Gaussians. The harness
reproduces the MLA 2.03 Whiteboard's forward process in a
pre-training board check before anything trains, audits the
diffusion network's hand-written gradients against centred finite
differences, and only then compares the two families with the
topic's own instruments: coverage by nearest-centre assignment,
variety inside each component, placement under the true density,
and sampling cost in network evaluations per sample. Neither family
reports a likelihood, so no likelihood comparison is made.

Fixed specification (from the MLA 2.03 Coding Session pack, section 4):
- Board check: retained share 0.64 per step, signal factor 0.8, noise
  factor 0.6, point 5.0, draws 0.5, -1.0, 0.0 and 1.5.
- Data: centres (-1.2, -0.4), (1.1, -0.6), (0.0, 1.3), equal weights,
  component standard deviation 0.35. Training 1,500 points, seed
  20261216; held out 600 points, seed 777.
- Adversarial pair: generator 4-32-32-2 (tanh hidden, linear output),
  1,282 parameters; discriminator 2-32-32-1 (tanh hidden, sigmoid
  output), 1,185 parameters. Adam (0.9, 0.999, lr 0.002), batches of
  256, 250 epochs, non-saturating generator objective. Training seed
  42; sample-audit seed 999.
- Diffusion: noise-prediction network 6-64-64-2 (tanh hidden, linear
  output), 4,738 parameters; the step description is sine and cosine
  of the step fraction at frequencies 1 and 2 cycles (four numbers).
  Fifty steps, noise variances rising evenly from 0.0001 to 0.02,
  variance-preserving. Adam, same coefficients and learning rate,
  batches of 256, 300 epochs, training seed 123; sampling walks
  backwards through all fifty steps, seed 555.
"""
import numpy as np

CENTRES = np.array([[-1.2, -0.4], [1.1, -0.6], [0.0, 1.3]])
COMP_SD = 0.35
LOG2PI = np.log(2.0 * np.pi)
T_STEPS = 50
BETAS = np.linspace(0.0001, 0.02, T_STEPS)
ALPHAS = 1.0 - BETAS
ALPHA_BAR = np.cumprod(ALPHAS)


def log_true_density(x):
    """Closed-form log density of the generating mixture, per point."""
    d2 = ((x[:, None, :] - CENTRES[None, :, :]) ** 2).sum(axis=2)
    comp = -LOG2PI - 2.0 * np.log(COMP_SD) - d2 / (2.0 * COMP_SD ** 2)
    m = comp.max(axis=1, keepdims=True)
    return m[:, 0] + np.log(np.exp(comp - m).mean(axis=1))


def make_data(n, seed):
    rng = np.random.default_rng(seed)
    comp = rng.integers(0, 3, size=n)
    return CENTRES[comp] + COMP_SD * rng.standard_normal((n, 2))


# ---------------------------------------------------------------- board check
def board_check():
    """Reproduce the MLA 2.03 Whiteboard forward process exactly."""
    point, draws = 5.0, [0.5, -1.0, 0.0, 1.5]
    centres, realised = [], []
    value = point
    for eps in draws:
        centre = 0.8 * value
        value = centre + 0.6 * eps
        centres.append(centre)
        realised.append(value)
    for got, want in zip(centres, [4.0, 3.44, 2.272, 1.818]):
        assert abs(got - want) < 5e-3, (got, want)
    for got, want in zip(realised, [4.3, 2.84, 2.272, 2.718]):
        assert abs(got - want) < 5e-3, (got, want)
    # Direct any-step formula: signal factor 0.8**t, retained share its
    # square, combined noise variance one minus the retained share.
    for t, contrib, spread in [(3, 2.56, 0.859), (5, 1.638, 0.945),
                               (10, 0.537, 0.994), (20, 0.058, 1.0)]:
        c = (0.8 ** t) * point
        s = np.sqrt(1.0 - 0.64 ** t)
        assert abs(c - contrib) < 5e-3, (t, c)
        assert abs(s - spread) < 5e-3, (t, s)
    print("board check: PASS (centres 4, 3.44, 2.272, 1.818; realised "
          "4.3, 2.84, 2.272, 2.718; step 3 centre 2.56 spread 0.859; "
          "step 20 contribution 0.058 spread 1.000)")
    return centres, realised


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
    def __init__(self, params, lr=0.002, b1=0.9, b2=0.999):
        self.params, self.lr, self.b1, self.b2 = params, lr, b1, b2
        self.m = [np.zeros_like(p) for p in params]
        self.v = [np.zeros_like(p) for p in params]
        self.t = 0

    def step(self, grads):
        self.t += 1
        for i, (p, g) in enumerate(zip(self.params, grads)):
            self.m[i] = self.b1 * self.m[i] + (1 - self.b1) * g
            self.v[i] = self.b2 * self.v[i] + (1 - self.b2) * g * g
            mh = self.m[i] / (1 - self.b1 ** self.t)
            vh = self.v[i] / (1 - self.b2 ** self.t)
            p -= self.lr * mh / (np.sqrt(vh) + 1e-8)


def mlp_forward(params, x, out_activation):
    """Tanh hidden layers; returns (output, cache)."""
    cache = [x]
    h = x
    n_layers = len(params) // 2
    for i in range(n_layers):
        z = h @ params[2 * i] + params[2 * i + 1]
        if i < n_layers - 1:
            h = np.tanh(z)
        elif out_activation == "sigmoid":
            h = 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))
        else:
            h = z
        cache.append((z, h))
    return h, cache


def mlp_backward(params, cache, dout, out_activation):
    grads = [None] * len(params)
    dh = dout
    n_layers = len(params) // 2
    for i in reversed(range(n_layers)):
        z, h = cache[i + 1]
        if i == n_layers - 1:
            dz = dh * h * (1 - h) if out_activation == "sigmoid" else dh
        else:
            dz = dh * (1 - h ** 2)
        inp = cache[0] if i == 0 else cache[i][1]
        grads[2 * i] = inp.T @ dz
        grads[2 * i + 1] = dz.sum(axis=0)
        dh = dz @ params[2 * i].T
    return grads, dh


def step_features(steps):
    """Four-number step description: sin/cos of the step fraction at
    one and two cycles."""
    frac = (steps + 1) / T_STEPS
    return np.stack([np.sin(2 * np.pi * frac), np.cos(2 * np.pi * frac),
                     np.sin(4 * np.pi * frac), np.cos(4 * np.pi * frac)],
                    axis=1)


# ------------------------------------------------------------- diffusion model
def diffusion_loss_and_grads(params, x0, steps, eps):
    ab = ALPHA_BAR[steps]
    xt = np.sqrt(ab)[:, None] * x0 + np.sqrt(1 - ab)[:, None] * eps
    inp = np.concatenate([xt, step_features(steps)], axis=1)
    pred, cache = mlp_forward(params, inp, "linear")
    diff = pred - eps
    loss = float((diff ** 2).mean())
    dout = 2.0 * diff / diff.size
    grads, _ = mlp_backward(params, cache, dout, "linear")
    return loss, grads


def gradient_audit(params, x0, steps, eps):
    _, grads = diffusion_loss_and_grads(params, x0, steps, eps)
    # A printed sample entry: first weight of the first layer.
    analytic = grads[0].flat[0]
    old = params[0].flat[0]
    h = 1e-5
    params[0].flat[0] = old + h
    lp, _ = diffusion_loss_and_grads(params, x0, steps, eps)
    params[0].flat[0] = old - h
    lm, _ = diffusion_loss_and_grads(params, x0, steps, eps)
    params[0].flat[0] = old
    numeric = (lp - lm) / (2 * h)
    print(f"gradient audit: hand {analytic:.6f} vs finite difference "
          f"{numeric:.6f} (agreement {abs(analytic - numeric):.2e})")
    assert abs(analytic - numeric) < 1e-6, (analytic, numeric)
    return analytic, numeric


def train_diffusion(params, data, rng, epochs=300):
    opt = Adam(params)
    first = last = None
    n = len(data)
    for epoch in range(epochs):
        perm = rng.permutation(n)
        total, batches = 0.0, 0
        for i in range(0, n, 256):
            idx = perm[i:i + 256]
            steps = rng.integers(0, T_STEPS, size=len(idx))
            eps = rng.standard_normal((len(idx), 2))
            loss, grads = diffusion_loss_and_grads(
                params, data[idx], steps, eps)
            opt.step(grads)
            total += loss
            batches += 1
        mean = total / batches
        if epoch == 0:
            first = mean
        last = mean
    print(f"diffusion training: noise-prediction MSE first epoch "
          f"{first:.3f}, last epoch {last:.3f} ({epochs} epochs)")
    return first, last


def sample_diffusion(params, n, rng):
    x = rng.standard_normal((n, 2))
    for t in reversed(range(T_STEPS)):
        steps = np.full(n, t)
        inp = np.concatenate([x, step_features(steps)], axis=1)
        eps_pred, _ = mlp_forward(params, inp, "linear")
        beta, alpha, ab = BETAS[t], ALPHAS[t], ALPHA_BAR[t]
        mean = (x - beta / np.sqrt(1 - ab) * eps_pred) / np.sqrt(alpha)
        if t > 0:
            ab_prev = ALPHA_BAR[t - 1]
            var = beta * (1 - ab_prev) / (1 - ab)
            x = mean + np.sqrt(var) * rng.standard_normal((n, 2))
        else:
            x = mean
    return x


# --------------------------------------------------------- adversarial pair
def train_gan(gen, disc, data, rng, epochs=250):
    opt_g, opt_d = Adam(gen), Adam(disc)
    n = len(data)
    for _ in range(epochs):
        perm = rng.permutation(n)
        for i in range(0, n, 256):
            real = data[perm[i:i + 256]]
            b = len(real)
            z = rng.standard_normal((b, 4))
            fake, gcache = mlp_forward(gen, z, "linear")
            # Discriminator on real, then on generated.
            for batch, target in [(real, 1.0), (fake, 0.0)]:
                out, dcache = mlp_forward(disc, batch, "sigmoid")
                dout = (out - target) / out.size
                dgrads, _ = mlp_backward(disc, dcache, dout, "sigmoid")
                opt_d.step(dgrads)
            # Generator, non-saturating objective (target real).
            fake, gcache = mlp_forward(gen, z, "linear")
            out, dcache = mlp_forward(disc, fake, "sigmoid")
            dout = (out - 1.0) / out.size
            _, dfake = mlp_backward(disc, dcache, dout, "sigmoid")
            ggrads, _ = mlp_backward(gen, gcache, dfake, "linear")
            opt_g.step(ggrads)
    print(f"adversarial training: {epochs} epochs complete")
    return gen, disc


# --------------------------------------------------------------------- audit
def audit(name, samples, real):
    d2 = ((samples[:, None, :] - CENTRES[None, :, :]) ** 2).sum(axis=2)
    assign = d2.argmin(axis=1)
    shares = np.array([(assign == k).mean() for k in range(3)])
    dists = np.sqrt(d2[np.arange(len(samples)), assign])
    spreads = np.array([samples[assign == k].std(axis=0).mean()
                        if (assign == k).sum() > 1 else float("nan")
                        for k in range(3)])
    logs = log_true_density(samples)
    low = float((logs < -3).mean())
    print(f"{name}: coverage shares "
          + ", ".join(f"{s:.3f}" for s in shares)
          + f"; mean distance {dists.mean():.3f}; per-component spread "
          + ", ".join(f"{s:.3f}" for s in spreads)
          + f"; mean log true density {logs.mean():.3f}; "
          f"low-density share {100 * low:.1f} percent")
    return shares, dists.mean(), spreads, logs.mean(), low


def main():
    board_check()
    train = make_data(1500, 20261216)
    held = make_data(600, 777)
    real_logs = log_true_density(held)
    print(f"data: 1500 train / 600 held out; real held-out mean log "
          f"true density {real_logs.mean():.3f}; low-density share "
          f"{100 * (real_logs < -3).mean():.1f} percent")

    rng = np.random.default_rng(20261216)
    gen = init_mlp(rng, [4, 32, 32, 2])
    disc = init_mlp(rng, [2, 32, 32, 1])
    diff = init_mlp(rng, [6, 64, 64, 2])
    print(f"parameters: generator {count_params(gen)}, discriminator "
          f"{count_params(disc)}, diffusion network {count_params(diff)}")
    assert count_params(gen) == 1282
    assert count_params(disc) == 1185
    assert count_params(diff) == 4738

    audit_rng = np.random.default_rng(7)
    steps = audit_rng.integers(0, T_STEPS, size=32)
    gradient_audit(diff, held[:32], steps,
                   audit_rng.standard_normal((32, 2)))

    train_gan(gen, disc, train, np.random.default_rng(42))
    train_diffusion(diff, train, np.random.default_rng(123))

    srng = np.random.default_rng(999)
    gan_samples = mlp_forward(gen, srng.standard_normal((600, 4)),
                              "linear")[0]
    diff_samples = sample_diffusion(diff, 600,
                                    np.random.default_rng(555))
    audit("real held-out", held, held)
    audit("adversarial samples", gan_samples, held)
    audit("diffusion samples", diff_samples, held)
    out_real, _ = mlp_forward(disc, held, "sigmoid")
    out_fake, _ = mlp_forward(disc, gan_samples, "sigmoid")
    print(f"final discriminator reading: {(out_real > 0.5).mean():.3f} "
          f"of real held-out data called real, "
          f"{(out_fake > 0.5).mean():.3f} of generated data called real")
    print("sampling cost: 1 network evaluation per adversarial sample, "
          "50 per diffusion sample (600 samples: 600 vs 30,000)")


if __name__ == "__main__":
    main()
