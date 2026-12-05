"""Benchmark harness: the paper's four metrics plus confidence intervals."""
from __future__ import annotations

import math
from dataclasses import replace
from typing import Dict, Iterable

import numpy as np

from mm.lob_env import AdvParams, EnvConfig, LOBMarketEnv


def run_episode(env: LOBMarketEnv, agent, seed: int, sigma: float | None = None):
    obs = env.reset(seed, sigma=sigma)
    quoted = 0
    info = {}
    for _ in range(env.n_steps):
        mode, d_bid, d_ask = agent.act(obs)
        obs, _, done, info = env.step(mode, d_bid, d_ask)
        quoted += int(info["quoted_bid"] or info["quoted_ask"])
        if done:
            break
    return info["wealth"], abs(info["inventory"]), quoted / env.n_steps, len(env.fill_log)


def evaluate(agent, cfg: EnvConfig, seeds: Iterable[int], adv: AdvParams | None = None,
             sigma: float | None = None) -> Dict[str, object]:
    env = LOBMarketEnv(cfg)
    env.set_adversary(adv or AdvParams())
    rows = [run_episode(env, agent, s, sigma) for s in seeds]
    w, inv, qr, fills = (np.array(c) for c in zip(*rows))
    n = len(w)
    std = float(w.std(ddof=1)) if n > 1 else 0.0
    return {
        "n": n,
        "wealth_mean": float(w.mean()),
        "wealth_ci95": 1.96 * std / math.sqrt(n) if n > 1 else 0.0,
        "wealth_std": std,
        "sharpe": float(w.mean() / std) if std > 0 else 0.0,   # paper: mean / std of terminal wealth
        "abs_inventory_mean": float(inv.mean()),
        "quoting_ratio": float(qr.mean()),
        "fills_mean": float(fills.mean()),
        "wealth": w,
    }


def paired_difference(a: np.ndarray, b: np.ndarray) -> Dict[str, float]:
    """Mean of (a - b) over identical seeds, with 95% CI."""
    d = a - b
    n = len(d)
    sd = float(d.std(ddof=1))
    return {"mean": float(d.mean()), "ci95": 1.96 * sd / math.sqrt(n)}


def scenarios(base: EnvConfig) -> Dict[str, Dict]:
    """Nominal and out-of-sample stress scenarios (none are used for tuning)."""
    return {
        "nominal": {"cfg": base},
        "high_vol (sigma=20)": {"cfg": base, "sigma": 20.0},
        "tight_competitor (0.6)": {"cfg": replace(base, bg_half_spread=0.6)},
        "wide_competitor (1.5)": {"cfg": replace(base, bg_half_spread=1.5)},
        "sell_pressure": {"cfg": base, "adv": AdvParams(b=-5.0, A_buy=7.5, A_sell=12.5)},
        "buy_pressure": {"cfg": base, "adv": AdvParams(b=5.0, A_buy=12.5, A_sell=7.5)},
    }