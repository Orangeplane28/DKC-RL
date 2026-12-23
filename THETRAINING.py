#!/usr/bin/env python3
"""
Train custom PPO with the settings in config.json. Any value can be overridden:
  python THETRAINING.py name=baseline seed=1 reward.section_reward=0
Watch with:  tensorboard --logdir runs
"""
import sys

from experiment import load_config, make_run_dir, seed_all
from makeenviornment import make_vec_env
from myPPO import PPO


def train_custom_ppo(cfg):
    env = make_vec_env(cfg)
    seed_all(cfg["seed"], env)
    agent = PPO(env, cfg["env"]["frame_skip"], **cfg["ppo"])
    run_dir = make_run_dir(cfg)
    print(f"{run_dir} on {agent.device}")
    try:
        agent.learn(cfg["total_steps"], run_dir)
        agent.save(run_dir / "final.pth")
    except KeyboardInterrupt:
        agent.save(run_dir / "interrupted.pth")
    finally:
        env.close()


if __name__ == "__main__":
    train_custom_ppo(load_config(sys.argv[1:]))
