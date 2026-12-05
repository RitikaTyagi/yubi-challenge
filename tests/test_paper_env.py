import numpy as np

from mm.arl.paper_env import HawkesARLEnv

OFFSETS = np.array([0.5, 0.5], dtype=np.float32)
PAPER_ADVERSARY = np.zeros(5, dtype=np.float32)  # u=0 -> b=0, A=10, k=1.5


def run_episode(seed, mode=0):
    env = HawkesARLEnv()
    env.reset(seed=seed)
    env.set_adversary_action(PAPER_ADVERSARY)
    env.set_quoting_mode(mode)
    rewards, lams, penalties = [], [], 0.0
    info = {}
    for _ in range(env.n_steps):
        _, r, _, _, info = env.step(OFFSETS)
        rewards.append(r)
        lams.append(info["lambda_buy"])
        penalties += env.phi * info["inventory"] ** 2 * env.dt
    return env, info, np.array(rewards), np.array(lams), penalties


def test_rewards_sum_to_terminal_wealth():
    # Accounting invariant: spread income must reach the reward.
    for seed in range(10):
        _, info, rewards, _, penalties = run_episode(seed)
        assert np.isclose(rewards.sum() + penalties, info["wealth"], atol=1e-8)


def test_hawkes_intensity_is_stationary():
    # Regression test for the explosive-Hawkes bug (lambda reached ~700).
    means, maxima = [], []
    for seed in range(30):
        _, _, _, lams, _ = run_episode(seed)
        means.append(lams.mean())
        maxima.append(lams.max())
    assert np.mean(means) < 40.0
    assert max(maxima) < 400.0


def test_same_seed_same_result():
    _, info_a, rewards_a, _, _ = run_episode(123)
    _, info_b, rewards_b, _, _ = run_episode(123)
    assert info_a["wealth"] == info_b["wealth"]
    assert np.array_equal(rewards_a, rewards_b)


def test_no_quote_mode_earns_nothing_from_spread():
    env, info, _, _, _ = run_episode(7, mode=3)
    assert env.inventory == 0 and env.cash == 0.0