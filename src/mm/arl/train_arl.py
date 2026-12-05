import argparse
import os
import time
import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import SAC, DQN
from stable_baselines3.common.vec_env import DummyVecEnv
from mm.arl.paper_env import HawkesARLEnv


def avellaneda_stoikov_quotes(env: HawkesARLEnv, gamma: float = 0.10) -> np.ndarray:
    """Analytical baseline MM used in Stage 1 adversary training."""
    rem_t = max(1.0 - (env.step_idx / float(env.n_steps)), 1e-3)
    half_spread = (1.0 / gamma) * np.log(1.0 + gamma / env.kappa_fill)
    skew = env.inventory * gamma * (env.sigma ** 2) * rem_t
    return np.array(
        [
            np.clip(half_spread + skew, 0.0, env.max_spread),
            np.clip(half_spread - skew, 0.0, env.max_spread),
        ],
        dtype=np.float32,
    )


class Stage1AdversaryEnv(gym.Env):
    """Stage 1: SAC Adversary maximizing negative reward of baseline MM."""

    def __init__(self):
        super().__init__()
        self.base_env = HawkesARLEnv(sigma_init=2.0, variable_vol=True)
        self.observation_space = self.base_env.observation_space
        self.action_space = gym.spaces.Box(low=-1.0, high=1.0, shape=(5,), dtype=np.float32)

    def reset(self, seed=None, options=None):
        self.obs, info = self.base_env.reset(seed=seed, options={"sigma": 2.0})
        self.base_env.set_quoting_mode(0)
        return self.obs, info

    def step(self, adv_action: np.ndarray):
        self.base_env.set_adversary_action(adv_action)
        mm_action = avellaneda_stoikov_quotes(self.base_env)
        self.obs, mm_reward, terminated, truncated, info = self.base_env.step(mm_action)
        reg_penalty = 0.02 * float(np.sum(np.square(adv_action)))
        return self.obs, -mm_reward - reg_penalty, terminated, truncated, info


class Stage2AlwaysQuotingEnv(gym.Env):
    """Stage 2: Always-Quoting SAC MM trained against frozen Stage 1 Adversary."""

    def __init__(self, adv_policy: SAC):
        super().__init__()
        self.base_env = HawkesARLEnv(sigma_init=2.0, variable_vol=True)
        self.adv_policy = adv_policy
        self.observation_space = self.base_env.observation_space
        self.action_space = self.base_env.action_space

    def reset(self, seed=None, options=None):
        self.obs, info = self.base_env.reset(seed=seed, options={"sigma": 2.0})
        self.base_env.set_quoting_mode(0)
        return self.obs, info

    def step(self, mm_action: np.ndarray):
        adv_action, _ = self.adv_policy.predict(self.obs, deterministic=False)
        self.base_env.set_adversary_action(adv_action)
        self.obs, mm_reward, terminated, truncated, info = self.base_env.step(mm_action)
        return self.obs, mm_reward, terminated, truncated, info


class Stage3MultiActionEnv(gym.Env):
    """Stage 3: 4-Action DQN MM trained on top of frozen Stage 2 SAC Quoter."""

    def __init__(self, adv_policy: SAC, sac_quoter: SAC):
        super().__init__()
        self.base_env = HawkesARLEnv(sigma_init=2.0, variable_vol=True)
        self.adv_policy = adv_policy
        self.sac_quoter = sac_quoter
        self.observation_space = self.base_env.observation_space
        self.action_space = gym.spaces.Discrete(4)

    def reset(self, seed=None, options=None):
        self.obs, info = self.base_env.reset(seed=seed, options={"sigma": 2.0})
        return self.obs, info

    def step(self, discrete_action: int):
        self.base_env.set_quoting_mode(int(discrete_action))
        adv_action, _ = self.adv_policy.predict(self.obs, deterministic=False)
        self.base_env.set_adversary_action(adv_action)
        mm_offsets, _ = self.sac_quoter.predict(self.obs, deterministic=True)
        self.obs, mm_reward, terminated, truncated, info = self.base_env.step(mm_offsets)
        return self.obs, mm_reward, terminated, truncated, info


def train_pipeline(episodes: int = 50_000, n_envs: int = 8) -> None:
    t_start = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    total_timesteps = episodes * 200  # 50,000 episodes * 200 steps = 10,000,000 steps
    os.makedirs("checkpoints", exist_ok=True)
    print(f"[INIT] Training Wang et al. (2025) 3-Stage ARL | Episodes/Stage: {episodes:,} | Device: {device} | Envs: {n_envs}")

    # Stage 1: SAC Adversary (train_freq=1000 matching paper)
    t1 = time.time()
    vec_s1 = DummyVecEnv([lambda: Stage1AdversaryEnv() for _ in range(n_envs)])
    adv_sac = SAC(
        "MlpPolicy",
        vec_s1,
        learning_rate=3e-4,
        batch_size=64,
        train_freq=1000,
        gradient_steps=1000,
        device=device,
        seed=42,
        verbose=0,
    )
    adv_sac.learn(total_timesteps=total_timesteps)
    adv_sac.save("checkpoints/stage1_adversary_sac")
    print(f"[STAGE 1 COMPLETE] SAC Adversary saved in {time.time() - t1:.1f}s")

    # Stage 2: Always-Quoting SAC Market Maker
    t2 = time.time()
    vec_s2 = DummyVecEnv([lambda: Stage2AlwaysQuotingEnv(adv_sac) for _ in range(n_envs)])
    mm_sac = SAC(
        "MlpPolicy",
        vec_s2,
        learning_rate=3e-4,
        batch_size=64,
        train_freq=1000,
        gradient_steps=1000,
        device=device,
        seed=43,
        verbose=0,
    )
    mm_sac.learn(total_timesteps=total_timesteps)
    mm_sac.save("checkpoints/stage2_always_quoting_sac")
    print(f"[STAGE 2 COMPLETE] Always-Quoting SAC MM saved in {time.time() - t2:.1f}s")

    # Stage 3: 4-Action DQN Market Maker (lr=1e-4, batch_size=64 matching paper)
    t3 = time.time()
    vec_s3 = DummyVecEnv([lambda: Stage3MultiActionEnv(adv_sac, mm_sac) for _ in range(n_envs)])
    mm_dqn = DQN(
        "MlpPolicy",
        vec_s3,
        learning_rate=1e-4,
        batch_size=64,
        train_freq=4,
        gradient_steps=1,
        exploration_fraction=0.25,
        device=device,
        seed=44,
        verbose=0,
    )
    mm_dqn.learn(total_timesteps=total_timesteps)
    mm_dqn.save("checkpoints/stage3_4action_dqn")
    print(f"[STAGE 3 COMPLETE] 4-Action DQN MM saved in {time.time() - t3:.1f}s")

    print(f"[ALL STAGES COMPLETE] Total wall-clock time: {(time.time() - t_start) / 60.0:.2f} minutes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=50_000, help="Episodes per stage (paper default: 50000)")
    parser.add_argument("--n-envs", type=int, default=8, help="Parallel vectorized environments")
    args = parser.parse_args()
    train_pipeline(episodes=args.episodes, n_envs=args.n_envs)
