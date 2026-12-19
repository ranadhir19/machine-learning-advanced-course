#!/usr/bin/env python3
"""MLA 2.04 Coding Session harness: tabular Q-learning and a
policy-gradient agent on one small world, graded against its exact
solution.

Course: Advanced Machine Learning - The Complete Course (MLA 2.04)
Companion repo: https://github.com/ranadhir19/machine-learning-advanced-course

Plain NumPy throughout; no RL library is used, so every update is
visible. The world is the MLA 2.04 Whiteboard's: two working states
plus terminal, discount 0.9; state 0 - advance to state 1 with
probability 0.8 and reward 2, stays with probability 0.2 and reward
0; wait stays with reward 0.5; state 1 - finish to terminal with
probability 0.9 and reward 10, stays with probability 0.1 and reward
0; retreat to state 0 with reward 0. The harness reproduces the
Whiteboard in a pre-training board check, computes the planning
reference by value iteration, and only then runs the two learners:
tabular Q-learning from sampled transitions alone, and REINFORCE
twice - raw returns, and returns judged against a learned per-state
running-value baseline (a teaching critic, not an actor-critic
implementation with bootstrapping).

Fixed specification (from the MLA 2.04 Coding Session pack, section 4):
- Board check: starting estimates (5, 8); one synchronous sweep
  returns 8.26, 5.0, 9.72, 4.5; the sampled update on (state 0,
  advance, reward 2, state 1) at step size 0.5 moves 7.0 to 8.1;
  softmax steps from parameters (0, 0) at step size 0.1 give
  taken-action probability 0.6457 for return 6 raw and 0.5498
  against baseline 4.
- Value iteration: sweeps to a change below 1e-12.
- Q-learning: step size 0.1, exploration 0.1, 3,000 episodes, cap
  100 steps, seed 20261217. The constant step size and constant
  exploration rate are named simplifications - the convergence
  theorem wants both to shrink - so the run is reported as
  approaching the truth with a residual error, never as converged.
- REINFORCE: step size 0.05, 2,000 episodes, seed 20261217; the
  baseline variant nudges its per-state value one tenth of the way
  toward each return actually observed from that state.
"""
import numpy as np

GAMMA = 0.9
# (state, action) -> list of (probability, next state, reward);
# actions: state 0 - 0 advance, 1 wait; state 1 - 0 finish, 1 retreat.
TRANS = {
    (0, 0): [(0.8, 1, 2.0), (0.2, 0, 0.0)],
    (0, 1): [(1.0, 0, 0.5)],
    (1, 0): [(0.9, 2, 10.0), (0.1, 1, 0.0)],
    (1, 1): [(1.0, 0, 0.0)],
}


def softmax(theta):
    e = np.exp(theta - theta.max())
    return e / e.sum()


def step(state, action, rng):
    x = rng.random()
    cumulative = 0.0
    for prob, next_state, reward in TRANS[(state, action)]:
        cumulative += prob
        if x < cumulative:
            return next_state, reward
    last = TRANS[(state, action)][-1]
    return last[1], last[2]


def board_check():
    v = np.array([5.0, 8.0])
    q_adv = 1.6 + GAMMA * (0.8 * v[1] + 0.2 * v[0])
    q_wait = 0.5 + GAMMA * v[0]
    q_fin = 9.0 + GAMMA * 0.1 * v[1]
    q_ret = GAMMA * v[0]
    assert abs(q_adv - 8.26) < 1e-9 and abs(q_wait - 5.0) < 1e-9
    assert abs(q_fin - 9.72) < 1e-9 and abs(q_ret - 4.5) < 1e-9
    assert abs((7.0 + 0.5 * ((2.0 + GAMMA * 8.0) - 7.0)) - 8.1) < 1e-9
    assert abs(softmax(np.array([0.3, -0.3]))[0] - 0.645656) < 1e-6
    assert abs(softmax(np.array([0.1, -0.1]))[0] - 0.549834) < 1e-6
    print("board check PASS: 8.26 / 5.0 / 9.72 / 4.5 / 8.1 / 0.6457 / 0.5498")


def value_iteration():
    v = np.zeros(2)
    sweeps = 0
    while True:
        vn = np.array([
            max(1.6 + GAMMA * (0.8 * v[1] + 0.2 * v[0]), 0.5 + GAMMA * v[0]),
            max(9.0 + GAMMA * 0.1 * v[1], GAMMA * v[0]),
        ])
        sweeps += 1
        if np.max(np.abs(vn - v)) < 1e-12:
            v = vn
            break
        v = vn
    q_star = np.array([
        [1.6 + GAMMA * (0.8 * v[1] + 0.2 * v[0]), 0.5 + GAMMA * v[0]],
        [9.0 + GAMMA * 0.1 * v[1], GAMMA * v[0]],
    ])
    print(f"value iteration: {sweeps} sweeps, V* = {v[0]:.3f} / {v[1]:.3f}")
    print("Q* =", np.round(q_star, 3).tolist())
    return v, q_star


def run_qlearning(q_star, seed=20261217, episodes=3000, alpha=0.1, eps=0.1):
    rng = np.random.default_rng(seed)
    q = np.zeros((2, 2))
    errors = {}
    first_below_half = None
    returns = []
    for ep in range(1, episodes + 1):
        state, steps, total, disc = 0, 0, 0.0, 1.0
        while state != 2 and steps < 100:
            if rng.random() < eps:
                action = int(rng.integers(2))
            else:
                action = int(np.argmax(q[state]))
            next_state, reward = step(state, action, rng)
            total += disc * reward
            disc *= GAMMA
            target = reward + (GAMMA * np.max(q[next_state]) if next_state != 2 else 0.0)
            q[state, action] += alpha * (target - q[state, action])
            state, steps = next_state, steps + 1
        returns.append(total)
        err = float(np.max(np.abs(q - q_star)))
        if ep in (100, 500, 1000, 3000):
            errors[ep] = err
        if first_below_half is None and err < 0.5:
            first_below_half = ep
    return q, errors, first_below_half, np.array(returns)


def run_reinforce(seed=20261217, use_baseline=False, episodes=2000, lr=0.05):
    rng = np.random.default_rng(seed)
    theta = np.zeros((2, 2))
    values = np.zeros(2)
    returns = []
    updates = []
    for ep in range(episodes):
        state, steps, traj = 0, 0, []
        while state != 2 and steps < 100:
            probs = softmax(theta[state])
            action = 0 if rng.random() < probs[0] else 1
            next_state, reward = step(state, action, rng)
            traj.append((state, action, reward))
            state, steps = next_state, steps + 1
        gains = []
        gain = 0.0
        for _, _, reward in reversed(traj):
            gain = reward + GAMMA * gain
            gains.append(gain)
        gains.reverse()
        returns.append(gains[0] if gains else 0.0)
        for (state, action, _), gain in zip(traj, gains):
            advantage = gain - (values[state] if use_baseline else 0.0)
            probs = softmax(theta[state])
            grad = -probs.copy()
            grad[action] += 1.0
            if ep < 200:
                updates.append(float(np.sum((lr * advantage * grad) ** 2)))
            theta[state] += lr * advantage * grad
            if use_baseline:
                values[state] += 0.1 * (gain - values[state])
    return theta, np.array(returns), float(np.mean(updates)), values


def main():
    board_check()
    _, q_star = value_iteration()
    q, errors, first_below, q_rets = run_qlearning(q_star)
    print("Q-learning final Q =", np.round(q, 3).tolist())
    print("max |Q-Q*| at 100/500/1000/3000:",
          {k: round(v, 3) for k, v in errors.items()},
          "error first below 0.5 at episode", first_below)
    print("Q-learning episode returns: first500 %.3f last500 %.3f"
          % (q_rets[:500].mean(), q_rets[-500:].mean()))
    for baseline in (False, True):
        theta, rets, upd, values = run_reinforce(use_baseline=baseline)
        print(f"PG baseline={baseline}: probs s0 {np.round(softmax(theta[0]), 4).tolist()} "
              f"s1 {np.round(softmax(theta[1]), 4).tolist()} "
              f"returns first500 {rets[:500].mean():.3f} last500 {rets[-500:].mean():.3f} "
              f"mean sq update (first 200 eps) {upd:.4f} Vtab {np.round(values, 2).tolist()}")


if __name__ == "__main__":
    main()
