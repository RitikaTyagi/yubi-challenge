"""One-off patch for paper_env.py (run once, then delete this script)."""
import sys

path = sys.argv[1]
s = open(path, newline="").read().replace("\r\n", "\n")


def swap(old, new):
    global s
    assert s.count(old) == 1, f"patch target not found exactly once:\n{old[:70]}"
    s = s.replace(old, new)


# 1) Snapshot wealth BEFORE fills, so spread income enters the reward
swap(
    "        b_n, A_buy, A_sell, k_buy, k_sell = self.adv_params\n",
    "        b_n, A_buy, A_sell, k_buy, k_sell = self.adv_params\n"
    "        prev_wealth = self.cash + self.inventory * self.S  # BEFORE any fill\n",
)
swap(
    "        prev_wealth = self.cash + self.inventory * self.S\n\n        # Variable volatility",
    "        # Variable volatility",
)

# 2) Fill probability uses the adversary's depth parameter k (paper: exp(-k * delta))
swap("np.exp(-self.kappa_fill * delta_ask)", "np.exp(-k_sell * delta_ask)")
swap("np.exp(-self.kappa_fill * delta_bid)", "np.exp(-k_buy * delta_bid)")

# 3) Stable Hawkes: mean-revert to baseline A, jump on each arrival
swap(
    "        self.lambda_buy = self.lambda_0 + (self.lambda_buy - self.lambda_0) * np.exp(-k_buy * self.dt) + A_buy * dN_buy\n"
    "        self.lambda_sell = self.lambda_0 + (self.lambda_sell - self.lambda_0) * np.exp(-k_sell * self.dt) + A_sell * dN_sell",
    "        self.lambda_buy += self.hk_speed * (A_buy - self.lambda_buy) * self.dt + self.hk_jump * dN_buy\n"
    "        self.lambda_sell += self.hk_speed * (A_sell - self.lambda_sell) * self.dt + self.hk_jump * dN_sell",
)
swap(
    "        self.price_impact = 0.10\n",
    "        self.price_impact = 0.10\n"
    "        self.hk_speed = 60.0  # mean-reversion speed (paper)\n"
    "        self.hk_jump = 40.0   # jump per arrival (paper); jump/speed = 0.67 < 1 -> stationary\n",
)

open(path, "w", newline="\n").write(s)
print("patched", path)