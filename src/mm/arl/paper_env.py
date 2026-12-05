import gymnasium as gym
import numpy as np
from gymnasium import spaces


class HawkesARLEnv(gym.Env):
    """
    Exact discrete-time Hawkes + Variable Volatility Market Making Environment
    following Wang, Ventre, & Polukarov (arXiv:2508.16589v1).
    """

    metadata = {"render_modes": ["human"]}

    def __init__(
        self,
        T: float = 1.0,
        dt: float = 0.005,
        sigma_init: float = 2.0,
        variable_vol: bool = True,
        phi: float = 0.01,
        max_inventory: int = 20,
        max_spread: float = 3.0,
    ):
        super().__init__()
        self.T = T
        self.dt = dt
        self.n_steps = int(round(T / dt))  # 200 steps per episode
        self.sigma_init = sigma_init
        self.variable_vol = variable_vol
        self.phi = phi
        self.max_inventory = max_inventory
        self.max_spread = max_spread

        # Baseline Hawkes & fill parameters from paper
        self.lambda_0 = 10.0
        self.A_0 = 10.0
        self.k_0 = 1.5
        self.kappa_fill = 1.5
        self.price_impact = 0.10
        self.hk_speed = 60.0  # mean-reversion speed (paper)
        self.hk_jump = 40.0   # jump per arrival (paper); jump/speed = 0.67 < 1 -> stationary

        # 6D State Vector: [time_frac, norm_inv, price_dev, norm_lam_buy, norm_lam_sell, norm_sigma]
        self.observation_space = spaces.Box(
            low=np.array([0.0, -1.0, -2.0, 0.0, 0.0, 0.0], dtype=np.float32),
            high=np.array([1.0, 1.0, 2.0, 15.0, 15.0, 150.0], dtype=np.float32),
        )

        # Continuous spread offsets [delta_bid, delta_ask] in [0, 3]
        self.action_space = spaces.Box(
            low=np.array([0.0, 0.0], dtype=np.float32),
            high=np.array([self.max_spread, self.max_spread], dtype=np.float32),
        )

        # Adversary parameters: [b_n, A_buy, A_sell, k_buy, k_sell]
        self.adv_params = np.array([0.0, self.A_0, self.A_0, self.k_0, self.k_0], dtype=np.float32)
        self.quoting_mode = 0  # 0: Both, 1: Bid-Only, 2: Ask-Only, 3: None
        self.reset()

    def set_adversary_action(self, u: np.ndarray) -> None:
        """Maps normalized adversary action u in [-1, 1]^5 to paper bounds."""
        u = np.clip(u, -1.0, 1.0)
        b_n = float(u[0]) * 5.0                      # [-5.0, 5.0]
        A_buy = 10.0 + float(u[1]) * 2.5             # [7.5, 12.5]
        A_sell = 10.0 + float(u[2]) * 2.5            # [7.5, 12.5]
        k_buy = 1.5 + float(u[3]) * 0.375            # [1.125, 1.875]
        k_sell = 1.5 + float(u[4]) * 0.375           # [1.125, 1.875]
        self.adv_params = np.array([b_n, A_buy, A_sell, k_buy, k_sell], dtype=np.float32)

    def set_quoting_mode(self, mode: int) -> None:
        assert mode in (0, 1, 2, 3), f"Invalid quoting mode: {mode}"
        self.quoting_mode = int(mode)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.step_idx = 0
        self.S_0 = float(options.get("S_0", 100.0)) if options else 100.0
        self.S = self.S_0
        self.sigma = float(options.get("sigma", self.sigma_init)) if options else self.sigma_init
        self.cash = 0.0
        self.inventory = 0
        self.lambda_buy = self.lambda_0
        self.lambda_sell = self.lambda_0
        self.quoting_mode = 0
        return self._get_obs(), {}

    def _get_obs(self) -> np.ndarray:
        return np.array(
            [
                self.step_idx / float(self.n_steps),
                self.inventory / float(self.max_inventory),
                (self.S - self.S_0) / self.S_0,
                self.lambda_buy / 50.0,
                self.lambda_sell / 50.0,
                self.sigma / 2.0,
            ],
            dtype=np.float32,
        )

    def step(self, action: np.ndarray):
        delta_bid = float(np.clip(action[0], 0.0, self.max_spread))
        delta_ask = float(np.clip(action[1], 0.0, self.max_spread))

        if self.quoting_mode == 0:
            quote_bid, quote_ask = True, True
        elif self.quoting_mode == 1:
            quote_bid, quote_ask = True, False
        elif self.quoting_mode == 2:
            quote_bid, quote_ask = False, True
        else:
            quote_bid, quote_ask = False, False

        # Hard inventory boundary protection
        if self.inventory >= self.max_inventory:
            quote_bid = False
        if self.inventory <= -self.max_inventory:
            quote_ask = False

        b_n, A_buy, A_sell, k_buy, k_sell = self.adv_params
        prev_wealth = self.cash + self.inventory * self.S  # BEFORE any fill

        # Hawkes order arrivals
        p_buy = 1.0 - np.exp(-self.lambda_buy * self.dt)
        p_sell = 1.0 - np.exp(-self.lambda_sell * self.dt)
        dN_buy = int(self.np_random.random() < p_buy)
        dN_sell = int(self.np_random.random() < p_sell)

        filled_bid, filled_ask = False, False
        if dN_buy == 1 and quote_ask:
            if self.np_random.random() < np.exp(-k_sell * delta_ask):
                filled_ask = True
                self.inventory -= 1
                self.cash += self.S + delta_ask

        if dN_sell == 1 and quote_bid:
            if self.np_random.random() < np.exp(-k_buy * delta_bid):
                filled_bid = True
                self.inventory += 1
                self.cash -= self.S - delta_bid

        # Variable volatility & mid-price evolution
        if self.variable_vol:
            vol_shock = float(self.np_random.normal(0.0, 0.25 * np.sqrt(self.dt)))
            self.sigma = float(np.clip(self.sigma + 2.0 * (self.sigma_init - self.sigma) * self.dt + vol_shock, 0.5, 250.0))

        dW = float(self.np_random.normal(0.0, np.sqrt(self.dt)))
        jump = self.price_impact * (dN_buy - dN_sell)
        self.S = max(1.0, self.S + b_n * self.dt + self.sigma * dW + jump)

        # Hawkes intensity decay + excitation
        self.lambda_buy += self.hk_speed * (A_buy - self.lambda_buy) * self.dt + self.hk_jump * dN_buy
        self.lambda_sell += self.hk_speed * (A_sell - self.lambda_sell) * self.dt + self.hk_jump * dN_sell

        new_wealth = self.cash + self.inventory * self.S
        reward = (new_wealth - prev_wealth) - self.phi * (self.inventory ** 2) * self.dt

        self.step_idx += 1
        terminated = self.step_idx >= self.n_steps
        info = {
            "wealth": new_wealth,
            "cash": self.cash,
            "inventory": self.inventory,
            "mid_price": self.S,
            "sigma": self.sigma,
            "filled_bid": filled_bid,
            "filled_ask": filled_ask,
            "lambda_buy": self.lambda_buy,
            "lambda_sell": self.lambda_sell,
        }
        return self._get_obs(), float(reward), terminated, False, info
