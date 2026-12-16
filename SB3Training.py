#!/usr/bin/env python3
"""
Train Stable Baselines 3 PPO with the settings in config.json, same overrides as THETRAINING.py:
  python SB3Training.py name=sb3_section_s0 seed=0
"""
import sys

import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback

from experiment import load_config, make_run_dir, seed_all
from makeenviornment import make_dkc_env


class SqueezeObservation(gym.ObservationWrapper):
    """(4, 84, 84, 1) -> (4, 84, 84), the channels-first image SB3 expects"""
    def __init__(self, env):
        super().__init__(env)
        self.observation_space = gym.spaces.Box(0, 255, env.observation_space.shape[:-1], np.uint8)

    def observation(self, obs):
        return obs.squeeze(-1)


def train_sb3_ppo(cfg):
    env = SqueezeObservation(make_dkc_env(**cfg["env"], **cfg["reward"]))
    seed_all(cfg["seed"], env)
    run_dir = make_run_dir(cfg)
    ppo = cfg["ppo"]
    model = PPO(
        "CnnPolicy", env,
        learning_rate=lambda remaining: ppo["lr"] * remaining,
        n_steps=ppo["timesteps_per_batch"],
        batch_size=ppo["timesteps_per_batch"] // ppo["num_minibatches"],
        n_epochs=ppo["n_updates_per_iteration"],
        gamma=ppo["gamma"],
        gae_lambda=ppo["lam"],
        clip_range=ppo["clip"],
        ent_coef=ppo["ent_coef"],
        vf_coef=1.0,
        max_grad_norm=ppo["max_grad_norm"],
        target_kl=ppo["target_kl"] / 1.5,  #SB3 stops at 1.5 * target_kl
        policy_kwargs={"share_features_extractor": False},  #myPPO has separate actor and critic CNNs
        tensorboard_log=str(run_dir),
        seed=cfg["seed"],
        verbose=1,
    )
    try:
        model.learn(cfg["total_steps"], callback=CheckpointCallback(ppo["checkpoint_every"], str(run_dir), "ckpt"))
        model.save(run_dir / "final")
    except KeyboardInterrupt:
        model.save(run_dir / "interrupted")
    finally:
        env.close()


if __name__ == "__main__":
    train_sb3_ppo(load_config(sys.argv[1:]))
