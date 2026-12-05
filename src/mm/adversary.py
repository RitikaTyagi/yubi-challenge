"""Search-based adversary: find the market parameters (drift b, arrival rates A,
depths k) that hurt an agent most. Replaces the paper's trained adversarial RL
policy with a deterministic, seedable random search."""
from __future__ import annotations

from typing import List, Tuple

import numpy as np

from mm.benchmark import evaluate
from mm.lob_env import A_RANGE, B_RANGE, K_RANGE, AdvParams, EnvConfig


def sample_params(rng: np.random.Generator) -> AdvParams:
    return AdvParams(
        b=float(rng.uniform(*B_RANGE)),
        A_buy=float(rng.uniform(*A_RANGE)), A_sell=float(rng.uniform(*A_RANGE)),
        k_buy=float(rng.uniform(*K_RANGE)), k_sell=float(rng.uniform(*K_RANGE)),
    )


def search_worst_case(agent, cfg: EnvConfig, n_candidates: int = 60, seeds=range(5000, 5010),
                      rng_seed: int = 0) -> Tuple[AdvParams, float, List[float]]:
    """Random search, score = mean terminal wealth of the agent (lower = worse for it).
    The extreme corners of the parameter box are always included."""
    rng = np.random.default_rng(rng_seed)
    corners = [
        AdvParams(b, ab, as_, kb, ks)
        for b in (B_RANGE[0], B_RANGE[1])
        for ab, as_ in ((A_RANGE[0], A_RANGE[1]), (A_RANGE[1], A_RANGE[0]))
        for kb, ks in ((K_RANGE[0], K_RANGE[0]), (K_RANGE[1], K_RANGE[1]))
    ]
    cands = corners + [sample_params(rng) for _ in range(n_candidates)]
    scores = [evaluate(agent, cfg, seeds, adv=a)["wealth_mean"] for a in cands]
    i = int(np.argmin(scores))
    return cands[i], float(scores[i]), scores