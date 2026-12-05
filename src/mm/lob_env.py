"""Order-book market-making environment.

Paper dynamics (Wang et al. 2025: Hawkes order flow, adversary-controlled drift /
arrival rate / depth, variable volatility, four quoting modes) executed against a
REAL limit order book (price-time priority) instead of a probabilistic fill model.

Mapping of the paper's fill probability exp(-k * delta) onto the book:
an arriving market order gets a random "reach" R ~ Exponential(k) and may only
execute at prices within R of the latent price S. Our quote at distance delta is
therefore reachable with probability exp(-k * delta), but only if no better-priced
or earlier-queued competitor order absorbs the flow first.

Units: the latent price S is a float in price units; book prices are integer
ticks (price = ticks * TICK).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List

import numpy as np

from mm.book import OrderBook, Side

TICK = 0.01
BOTH, BID_ONLY, ASK_ONLY, NONE = 0, 1, 2, 3
MM, BG, TAKER = "MM", "BG", "TAKER"

# Adversary bounds (paper): drift b, baseline arrival rate A, depth k
B_RANGE = (-5.0, 5.0)
A_RANGE = (7.5, 12.5)
K_RANGE = (1.125, 1.875)


@dataclass
class EnvConfig:
    T: float = 1.0
    dt: float = 0.005
    S0: float = 100.0
    sigma0: float = 2.0
    variable_vol: bool = True
    vol_of_vol: float = 0.25
    vol_reversion: float = 2.0
    phi: float = 0.01              # running inventory penalty
    max_inventory: int = 20        # hard risk limit
    max_spread: float = 3.0
    hk_speed: float = 60.0         # Hawkes mean-reversion speed (paper)
    hk_jump: float = 40.0          # Hawkes jump per arrival (paper); 40/60 < 1 -> stationary
    price_impact: float = 0.10
    bg_half_spread: float = 1.0    # competitor's quote distance from S
    bg_size: int = 1


@dataclass
class AdvParams:
    b: float = 0.0
    A_buy: float = 10.0
    A_sell: float = 10.0
    k_buy: float = 1.5
    k_sell: float = 1.5

    def clipped(self) -> "AdvParams":
        return AdvParams(
            float(np.clip(self.b, *B_RANGE)),
            float(np.clip(self.A_buy, *A_RANGE)),
            float(np.clip(self.A_sell, *A_RANGE)),
            float(np.clip(self.k_buy, *K_RANGE)),
            float(np.clip(self.k_sell, *K_RANGE)),
        )


class LOBMarketEnv:
    def __init__(self, cfg: EnvConfig | None = None) -> None:
        self.cfg = cfg or EnvConfig()
        self.n_steps = int(round(self.cfg.T / self.cfg.dt))
        self.adv = AdvParams()
        self.reset(0)

    # ------------------------------------------------------------------
    def set_adversary(self, adv: AdvParams) -> None:
        self.adv = adv.clipped()

    def reset(self, seed: int = 0, sigma: float | None = None) -> np.ndarray:
        c = self.cfg
        self.rng = np.random.default_rng(seed)
        self.book = OrderBook()
        self.step_idx = 0
        self.S = c.S0
        self.sigma = c.sigma0 if sigma is None else float(sigma)
        self.sigma_ref = self.sigma
        self.cash = 0.0
        self.inventory = 0
        self.lam_buy = self.adv.A_buy
        self.lam_sell = self.adv.A_sell
        self.fill_log: List[Dict] = []   # every MM fill, for tests and benchmarks
        self._refresh_competitor()
        return self._obs()

    def _obs(self) -> np.ndarray:
        c = self.cfg
        return np.array(
            [
                self.step_idx / self.n_steps,
                self.inventory / c.max_inventory,
                (self.S - c.S0) / c.S0,
                self.lam_buy / 50.0,
                self.lam_sell / 50.0,
                self.sigma / 2.0,
                self.comp_half,   # competitor's quoted half-spread, read off the book
            ],
            dtype=np.float32,
        )

    # ------------------------------------------------------------------
    def _refresh_competitor(self) -> None:
        c = self.cfg
        self.book.cancel_all(BG)
        bid = math.floor((self.S - c.bg_half_spread) / TICK)
        ask = math.ceil((self.S + c.bg_half_spread) / TICK)
        self.book.submit(BG, Side.BUY, bid, c.bg_size)
        self.book.submit(BG, Side.SELL, ask, c.bg_size)
        self.comp_half = (ask - bid) * TICK / 2.0   # what an agent sees in the book

    def _record(self, fills, s_start: float) -> None:
        for f in fills:
            if f.maker_owner != MM:
                continue
            price = f.price * TICK
            if f.taker_side is Side.BUY:      # a buyer lifted our ask: we SOLD
                self.inventory -= f.qty
                self.cash += price * f.qty
                side = "ask"
            else:                              # a seller hit our bid: we BOUGHT
                self.inventory += f.qty
                self.cash -= price * f.qty
                side = "bid"
            self.fill_log.append(
                {"step": self.step_idx, "side": side, "price": price, "qty": f.qty, "S": s_start}
            )

    # ------------------------------------------------------------------
    def step(self, mode: int, delta_bid: float, delta_ask: float):
        c = self.cfg
        if mode not in (BOTH, BID_ONLY, ASK_ONLY, NONE):
            raise ValueError(f"invalid mode {mode}")
        a = self.adv
        s_start = self.S
        prev_wealth = self.cash + self.inventory * self.S   # BEFORE any fill

        delta_bid = float(np.clip(delta_bid, 0.0, c.max_spread))
        delta_ask = float(np.clip(delta_ask, 0.0, c.max_spread))
        quote_bid = mode in (BOTH, BID_ONLY)
        quote_ask = mode in (BOTH, ASK_ONLY)
        # hard risk limits
        if self.inventory >= c.max_inventory:
            quote_bid = False
        if self.inventory <= -c.max_inventory:
            quote_ask = False

        # 1) competitor quotes first, then ours (so we queue behind it at equal prices)
        self._refresh_competitor()
        self.book.cancel_all(MM)
        if quote_bid:
            self.book.submit(MM, Side.BUY, math.floor((self.S - delta_bid) / TICK), 1)
        if quote_ask:
            self.book.submit(MM, Side.SELL, math.ceil((self.S + delta_ask) / TICK), 1)

        # 2) Hawkes arrivals -> market orders with exponential reach
        p_buy = 1.0 - math.exp(-self.lam_buy * c.dt)
        p_sell = 1.0 - math.exp(-self.lam_sell * c.dt)
        dN_buy = int(self.rng.random() < p_buy)
        dN_sell = int(self.rng.random() < p_sell)
        if dN_buy:
            reach = self.rng.exponential(1.0 / a.k_buy)
            limit = math.floor((self.S + reach) / TICK)
            _, fills = self.book.submit(TAKER, Side.BUY, limit, 1, rest=False)
            self._record(fills, s_start)
        if dN_sell:
            reach = self.rng.exponential(1.0 / a.k_sell)
            limit = math.ceil((self.S - reach) / TICK)
            _, fills = self.book.submit(TAKER, Side.SELL, limit, 1, rest=False)
            self._record(fills, s_start)

        # 3) latent price, volatility, Hawkes intensity
        if c.variable_vol:
            shock = float(self.rng.normal(0.0, c.vol_of_vol * math.sqrt(c.dt)))
            self.sigma = float(np.clip(
                self.sigma + c.vol_reversion * (self.sigma_ref - self.sigma) * c.dt + shock, 0.5, 250.0))
        dW = float(self.rng.normal(0.0, math.sqrt(c.dt)))
        self.S = max(1.0, self.S + a.b * c.dt + self.sigma * dW + c.price_impact * (dN_buy - dN_sell))
        self.lam_buy += c.hk_speed * (a.A_buy - self.lam_buy) * c.dt + c.hk_jump * dN_buy
        self.lam_sell += c.hk_speed * (a.A_sell - self.lam_sell) * c.dt + c.hk_jump * dN_sell

        wealth = self.cash + self.inventory * self.S
        reward = (wealth - prev_wealth) - c.phi * self.inventory ** 2 * c.dt
        self.step_idx += 1
        done = self.step_idx >= self.n_steps
        info = {
            "wealth": wealth, "cash": self.cash, "inventory": self.inventory,
            "mid_price": self.S, "sigma": self.sigma,
            "quoted_bid": quote_bid, "quoted_ask": quote_ask,
            "lam_buy": self.lam_buy, "lam_sell": self.lam_sell,
            "penalty": c.phi * self.inventory ** 2 * c.dt,
        }
        return self._obs(), float(reward), done, info