"""Quoting agents. All agents see only the observation vector (no hidden state).

obs = [t/T, inventory/max_inv, (S-S0)/S0, lam_buy/50, lam_sell/50, sigma/2, competitor_half_spread]
act(obs) -> (mode, delta_bid, delta_ask)   (deltas are distances from the latent price)
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from mm.lob_env import ASK_ONLY, BID_ONLY, BOTH, NONE


def decode(obs, max_inventory: int):
    return {
        "t": float(obs[0]),
        "q": int(round(float(obs[1]) * max_inventory)),
        "lam_buy": float(obs[3]) * 50.0,
        "lam_sell": float(obs[4]) * 50.0,
        "sigma": float(obs[5]) * 2.0,
        "comp": float(obs[6]),
    }


class FixedSpreadAgent:
    """Baseline: symmetric fixed distance, no inventory control."""

    name = "fixed_spread"

    def __init__(self, delta: float = 0.5) -> None:
        self.delta = delta

    def act(self, obs):
        return BOTH, self.delta, self.delta


class AvellanedaStoikovAgent:
    """Avellaneda-Stoikov (2008) quotes.

    reservation price r = s - q * gamma * sigma^2 * (T - t)
    total spread     = gamma * sigma^2 * (T - t) + (2 / gamma) * ln(1 + gamma / k)
    offsets from the latent price:  bid = half + skew,  ask = half - skew
    """

    name = "avellaneda_stoikov"

    def __init__(self, gamma: float = 0.1, k: float = 1.5, max_inventory: int = 20,
                 undercut: bool = True, margin: float = 0.02, min_half: float = 0.1) -> None:
        self.gamma, self.k, self.max_inventory = gamma, k, max_inventory
        self.undercut, self.margin, self.min_half = undercut, margin, min_half

    def offsets(self, s):
        tau = max(1.0 - s["t"], 0.0)
        var_term = self.gamma * s["sigma"] ** 2 * tau
        half = var_term / 2.0 + math.log(1.0 + self.gamma / self.k) / self.gamma
        if self.undercut:  # price competition: sit just inside the competitor, never below min_half
            half = max(min(half, s["comp"] - self.margin), self.min_half)
        skew = s["q"] * var_term   # inventory skew is applied AFTER the cap
        return half + skew, half - skew

    def act(self, obs):
        d_bid, d_ask = self.offsets(decode(obs, self.max_inventory))
        return BOTH, max(d_bid, 0.0), max(d_ask, 0.0)


@dataclass
class ControllerParams:
    soft_inventory: float = 0.5   # fraction of the hard limit where we stop adding risk
    pull_intensity: float = 60.0  # Hawkes intensity above which we pull the exposed side
    widen: float = 0.0            # extra distance per unit of excess intensity / 50


class FourModeController(AvellanedaStoikovAgent):
    """A-S quotes plus a rule-based choice among the paper's four modes.

    - near the inventory limit: quote only the side that reduces inventory
    - buy-flow burst (high lam_buy): our ASK is exposed to toxic flow -> pull it (BID_ONLY)
    - sell-flow burst (high lam_sell): pull the BID (ASK_ONLY)
    - both bursting: NONE
    """

    name = "four_mode_controller"

    def __init__(self, params: ControllerParams | None = None, **kw) -> None:
        super().__init__(**kw)
        self.p = params or ControllerParams()

    def act(self, obs):
        s = decode(obs, self.max_inventory)
        d_bid, d_ask = self.offsets(s)
        excess = max(s["lam_buy"], s["lam_sell"]) - 25.0
        extra = self.p.widen * max(excess, 0.0) / 50.0
        d_bid, d_ask = max(d_bid + extra, 0.0), max(d_ask + extra, 0.0)

        hot_buy = s["lam_buy"] > self.p.pull_intensity
        hot_sell = s["lam_sell"] > self.p.pull_intensity
        if hot_buy and hot_sell:
            return NONE, d_bid, d_ask
        soft = self.p.soft_inventory * self.max_inventory
        pull_ask = hot_buy or s["q"] <= -soft      # short already, or buy burst
        pull_bid = hot_sell or s["q"] >= soft      # long already, or sell burst
        if pull_ask and pull_bid:
            return NONE, d_bid, d_ask
        if pull_ask:
            return BID_ONLY, d_bid, d_ask
        if pull_bid:
            return ASK_ONLY, d_bid, d_ask
        return BOTH, d_bid, d_ask


def default_agents(max_inventory: int = 20):
    """The three agents compared in the benchmark. Parameters were chosen on
    TRAINING seeds only (0-39) by `python -m mm.tune`; benchmark seeds start at 10000."""
    return [
        FixedSpreadAgent(delta=0.7),
        AvellanedaStoikovAgent(gamma=0.2, max_inventory=max_inventory),
        FourModeController(ControllerParams(0.5, 80.0, 0.0), gamma=0.2, max_inventory=max_inventory),
    ]