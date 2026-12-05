"""Reproduce the parameter choices in agents.default_agents().

Uses TRAINING seeds 0-39 only, nominal market plus random adversary draws and
competitor widths 0.8 / 1.0 / 1.2. The benchmark (seeds 10000+, competitor widths
0.6 and 1.5, high volatility, worst-case adversary) never sees these seeds or scenarios.
Run: python -m mm.tune   (about 40 seconds)
"""
from __future__ import annotations

import itertools
from dataclasses import replace

import numpy as np

from mm.adversary import sample_params
from mm.agents import AvellanedaStoikovAgent, ControllerParams, FixedSpreadAgent, FourModeController
from mm.benchmark import evaluate
from mm.lob_env import AdvParams, EnvConfig

TRAIN_SEEDS = range(0, 40)


def main() -> None:
    base = EnvConfig()
    rng = np.random.default_rng(777)
    train = [(base, AdvParams())] + [
        (replace(base, bg_half_spread=w), sample_params(rng)) for w in (0.8, 1.2, 1.0)
    ]

    def sharpe(agent) -> float:
        return float(np.mean([evaluate(agent, c, TRAIN_SEEDS, adv=a)["sharpe"] for c, a in train]))

    print("fixed spread (train sharpe, delta):")
    for d in (0.3, 0.5, 0.7, 0.8, 1.0):
        print(f"  {sharpe(FixedSpreadAgent(d)):.2f}  {d}")
    print("Avellaneda-Stoikov (train sharpe, gamma):")
    for g in (0.02, 0.05, 0.1, 0.2, 0.4):
        print(f"  {sharpe(AvellanedaStoikovAgent(gamma=g)):.2f}  {g}")
    print("controller grid at gamma=0.2 (soft_inventory, pull_intensity, widen):")
    rows = []
    for soft, pull, wid in itertools.product((0.3, 0.5, 0.8), (40, 60, 80, 1e9), (0.0, 0.5, 1.0)):
        rows.append((sharpe(FourModeController(ControllerParams(soft, pull, wid), gamma=0.2)), (soft, pull, wid)))
    for s, p in sorted(rows, reverse=True)[:6]:
        print(f"  {s:.2f}  {p}")


if __name__ == "__main__":
    main()