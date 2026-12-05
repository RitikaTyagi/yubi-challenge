import numpy as np
import pytest

from mm.lob_env import (
    BID_ONLY, BOTH, NONE, AdvParams, EnvConfig, LOBMarketEnv,
)


def run(env, seed, policy, adv=None):
    env.set_adversary(adv or AdvParams())
    env.reset(seed)
    rewards, infos = [], []
    for _ in range(env.n_steps):
        obs = env._obs()
        mode, db, da = policy(obs)
        _, r, done, info = env.step(mode, db, da)
        rewards.append(r)
        infos.append(info)
        # book invariants after EVERY step
        bb, ba = env.book.best_bid(), env.book.best_ask()
        assert bb is None or ba is None or bb < ba
        assert env.book.self_trade_cancels == 0
        if done:
            break
    return np.array(rewards), infos


def both(delta):
    return lambda obs: (BOTH, delta, delta)


def test_rewards_sum_to_terminal_wealth():
    env = LOBMarketEnv()
    for seed in range(10):
        rewards, infos = run(env, seed, both(0.5))
        pens = sum(i["penalty"] for i in infos)
        assert np.isclose(rewards.sum() + pens, infos[-1]["wealth"], atol=1e-8)


def test_inventory_and_cash_match_fill_log():
    env = LOBMarketEnv()
    for seed in range(10):
        _, infos = run(env, seed, both(0.3))
        inv = sum(f["qty"] if f["side"] == "bid" else -f["qty"] for f in env.fill_log)
        cash = sum((-1 if f["side"] == "bid" else 1) * f["price"] * f["qty"] for f in env.fill_log)
        assert inv == env.inventory
        assert np.isclose(cash, env.cash)


def test_fills_never_better_than_quoted():
    env = LOBMarketEnv()
    deltas = [0.2, 0.5, 0.9]
    for seed in range(10):
        d = deltas[seed % 3]
        run(env, seed, both(d))
        for f in env.fill_log:
            if f["side"] == "ask":
                assert f["price"] >= f["S"] + d - 1e-9
            else:
                assert f["price"] <= f["S"] - d + 1e-9


def test_inventory_hard_limit_under_extreme_adversary():
    cfg = EnvConfig(max_inventory=5)
    env = LOBMarketEnv(cfg)
    for seed in range(10):
        for adv in (AdvParams(b=-5, A_buy=7.5, A_sell=12.5, k_buy=1.875, k_sell=1.125),
                    AdvParams(b=5, A_buy=12.5, A_sell=7.5, k_buy=1.125, k_sell=1.875)):
            _, infos = run(env, seed, lambda o: (BID_ONLY, 0.0, 3.0), adv)
            assert max(abs(i["inventory"]) for i in infos) <= 5
    # and the limit is actually reached, i.e. the test exercises it
    assert max(abs(i["inventory"]) for i in infos) == 5


def test_no_quote_mode_is_flat_and_leaves_no_orders():
    env = LOBMarketEnv()
    _, infos = run(env, 3, lambda o: (NONE, 0.0, 0.0))
    assert env.inventory == 0 and env.cash == 0.0 and not env.fill_log
    assert env.book.orders_of("MM") == []


def test_one_sided_mode_never_sells():
    env = LOBMarketEnv()
    _, infos = run(env, 4, lambda o: (BID_ONLY, 0.3, 0.3))
    assert all(f["side"] == "bid" for f in env.fill_log)
    assert env.fill_log  # it did trade


def test_price_priority_competitor_blocks_wide_quotes():
    # competitor quotes 1.0 away with size 1; our quotes at 1.5 are never reached
    env = LOBMarketEnv(EnvConfig(bg_half_spread=1.0, bg_size=1))
    for seed in range(5):
        run(env, seed, both(1.5))
        assert env.fill_log == []


def test_tighter_quotes_trade_more_than_wider_quotes():
    env = LOBMarketEnv()
    tight = wide = 0
    for seed in range(20):
        run(env, seed, both(0.2)); tight += len(env.fill_log)
        run(env, seed, both(0.9)); wide += len(env.fill_log)
    assert tight > wide > 0


def test_deterministic_given_seed_and_seed_sensitive():
    env = LOBMarketEnv()
    r1, i1 = run(env, 11, both(0.5))
    r2, i2 = run(env, 11, both(0.5))
    r3, i3 = run(env, 12, both(0.5))
    assert np.array_equal(r1, r2) and i1[-1]["wealth"] == i2[-1]["wealth"]
    assert not np.array_equal(r1, r3)


def test_hawkes_intensity_is_stationary():
    env = LOBMarketEnv()
    means, maxima = [], []
    for seed in range(30):
        _, infos = run(env, seed, both(0.5))
        lam = np.array([i["lam_buy"] for i in infos])
        means.append(lam.mean()); maxima.append(lam.max())
    assert np.mean(means) < 40.0 and max(maxima) < 400.0


def test_invalid_mode_rejected():
    env = LOBMarketEnv()
    with pytest.raises(ValueError):
        env.step(7, 0.5, 0.5)