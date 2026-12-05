import numpy as np

from mm.adversary import search_worst_case
from mm.agents import (
    AvellanedaStoikovAgent, ControllerParams, FixedSpreadAgent, FourModeController, default_agents,
)
from mm.benchmark import evaluate, paired_difference
from mm.lob_env import (
    A_RANGE, ASK_ONLY, B_RANGE, BID_ONLY, BOTH, K_RANGE, NONE, AdvParams, EnvConfig,
)
from mm.run import main

MAX_INV = 20


def make_obs(q=0, lam_buy=10.0, lam_sell=10.0, comp=1.0, t=0.0, sigma=2.0):
    return np.array([t, q / MAX_INV, 0.0, lam_buy / 50, lam_sell / 50, sigma / 2, comp], dtype=np.float32)


def test_avellaneda_stoikov_skews_against_inventory():
    ag = AvellanedaStoikovAgent(gamma=0.2, max_inventory=MAX_INV)
    _, bid0, ask0 = ag.act(make_obs(q=0, comp=5.0))
    assert np.isclose(bid0, ask0)
    _, bid_long, ask_long = ag.act(make_obs(q=3, comp=5.0))
    assert bid_long > bid0 and ask_long < ask0          # long: sell more eagerly, buy less
    _, bid_short, ask_short = ag.act(make_obs(q=-3, comp=5.0))
    assert bid_short < bid0 and ask_short > ask0
    assert min(bid_long, ask_long, bid_short, ask_short) >= 0.0


def test_avellaneda_stoikov_sits_inside_the_competitor():
    ag = AvellanedaStoikovAgent(gamma=0.2, max_inventory=MAX_INV)
    _, bid, ask = ag.act(make_obs(q=0, comp=0.6))
    assert bid < 0.6 and ask < 0.6
    _, bid_far, _ = ag.act(make_obs(q=0, comp=5.0))
    assert bid_far > 0.6          # with no competitor pressure it uses the model spread


def test_controller_mode_logic():
    ag = FourModeController(ControllerParams(0.5, 80.0, 0.0), gamma=0.2, max_inventory=MAX_INV)
    assert ag.act(make_obs())[0] == BOTH
    assert ag.act(make_obs(q=12))[0] == ASK_ONLY        # long: stop buying
    assert ag.act(make_obs(q=-12))[0] == BID_ONLY       # short: stop selling
    assert ag.act(make_obs(lam_buy=120))[0] == BID_ONLY  # buy burst: pull the exposed ask
    assert ag.act(make_obs(lam_sell=120))[0] == ASK_ONLY
    assert ag.act(make_obs(lam_buy=120, lam_sell=120))[0] == NONE


def test_agents_respect_risk_limit_under_every_corner_adversary():
    from mm.lob_env import LOBMarketEnv
    cfg = EnvConfig()
    corners = [AdvParams(b, ab, as_, k, k)
               for b in B_RANGE for ab, as_ in ((A_RANGE[0], A_RANGE[1]), (A_RANGE[1], A_RANGE[0]))
               for k in K_RANGE]
    for ag in default_agents(cfg.max_inventory):
        for adv in corners:
            env = LOBMarketEnv(cfg)
            env.set_adversary(adv)
            obs = env.reset(1)
            for _ in range(env.n_steps):
                obs, _, _, info = env.step(*ag.act(obs))
                assert abs(info["inventory"]) <= cfg.max_inventory
                assert np.isfinite(info["wealth"])


def test_adapts_when_competitor_gets_tighter():
    # Regression for a flawed assumption found in testing: book-blind agents earned nothing
    # once the competitor quoted tighter than they did.
    from dataclasses import replace
    cfg = replace(EnvConfig(), bg_half_spread=0.6)
    blind = evaluate(FixedSpreadAgent(0.7), cfg, range(20))
    aware = evaluate(AvellanedaStoikovAgent(gamma=0.2), cfg, range(20))
    assert blind["fills_mean"] == 0.0
    assert aware["fills_mean"] > 5 and aware["wealth_mean"] > 0


def test_paired_difference_and_sharpe():
    d = paired_difference(np.array([1.0, 2.0, 3.0]), np.zeros(3))
    assert np.isclose(d["mean"], 2.0)
    r = evaluate(FixedSpreadAgent(0.7), EnvConfig(), range(20))
    w = r["wealth"]
    assert np.isclose(r["sharpe"], w.mean() / w.std(ddof=1))
    assert r["wealth_ci95"] > 0 and 0.0 <= r["quoting_ratio"] <= 1.0


def test_adversary_search_deterministic_and_in_bounds():
    ag = AvellanedaStoikovAgent(gamma=0.2)
    a1, s1, _ = search_worst_case(ag, EnvConfig(), n_candidates=4, seeds=range(5000, 5003), rng_seed=3)
    a2, s2, _ = search_worst_case(ag, EnvConfig(), n_candidates=4, seeds=range(5000, 5003), rng_seed=3)
    assert a1 == a2 and s1 == s2
    assert B_RANGE[0] <= a1.b <= B_RANGE[1]
    assert A_RANGE[0] <= a1.A_buy <= A_RANGE[1] and K_RANGE[0] <= a1.k_sell <= K_RANGE[1]


def test_run_entry_point_quick(capsys):
    out = main(["--episodes", "3", "--search", "2"])
    text = capsys.readouterr().out
    assert "nominal" in text and "worst-case adversary search" in text
    assert set(out["worst_case"]) == {"fixed_spread", "avellaneda_stoikov", "four_mode_controller"}