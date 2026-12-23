#!/usr/bin/env python3
"""
Train custom PPO with the settings in config.json. Any value can be overridden:
  python THETRAINING.py name=baseline seed=1 reward.section_reward=0
A configs/*.json file is layered on config.json first, overrides still apply on top:
  python THETRAINING.py --config configs/sect.json name=sect_s1 seed=1
Continue a run from its newest checkpoint, with its own config:
  python THETRAINING.py --resume runs/<run>
Watch with:  tensorboard --logdir runs
"""
import json
import sys
from pathlib import Path

from evaluate import periodic_eval
from experiment import load_config, make_run_dir, seed_all
from makeenviornment import make_vec_env
from myPPO import PPO


def train_custom_ppo(cfg, run_dir=None):
    env = make_vec_env(cfg)
    seed_all(cfg["seed"], env)
    agent = PPO(env, cfg["env"]["frame_skip"], **cfg["ppo"])
    if run_dir:
        agent.load(max(run_dir.glob("*.pth"), key=lambda p: p.stat().st_mtime), resume=True)
        #emulator states aren't saved: the envs restart their episodes, with no-op starts the first run didn't use
        env.reset(seed=cfg["seed"] + agent.logger['timesteps'])
    else:
        run_dir = make_run_dir(cfg)
    print(f"{run_dir} on {agent.device}")
    try:
        agent.learn(cfg["total_steps"], run_dir, evaluate=periodic_eval(run_dir))
        agent.save(run_dir / "final.pth")
    except KeyboardInterrupt:
        agent.save(run_dir / "interrupted.pth")
    finally:
        env.close()


if __name__ == "__main__":
    if sys.argv[1:2] == ["--resume"]:
        run_dir = Path(sys.argv[2])
        train_custom_ppo(json.loads((run_dir / "config.json").read_text()), run_dir)
    elif sys.argv[1:2] == ["--config"]:
        train_custom_ppo(load_config(sys.argv[3:], sys.argv[2]))
    else:
        train_custom_ppo(load_config(sys.argv[1:]))
