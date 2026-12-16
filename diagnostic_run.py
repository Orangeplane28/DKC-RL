#!/usr/bin/env python3
"""
Short post-fix diagnostic run (~200k steps). Same setup as THETRAINING.py,
only the step count and save paths differ. Question it answers: do Fixes 1-3
produce sane PPO dynamics (critic loss settling, KL controlled)? It does NOT
test whether DK makes level progress -- the reward has no progress term yet.

Before running:  mv logs logs_pre_fix   (myPPO writes to logs/ unconditionally)
Watch with:      tensorboard --logdir logs
"""
import json
import os
from datetime import datetime

import torch

from makeenviornment import make_dkc_env
from myPPO import PPO

TOTAL_STEPS = 200_000

with open("best_hyperparameters.json") as f:
    config = json.load(f)
# These two keys never reached PPO (it reads n_updates_per_iteration /
# timesteps_per_batch); drop them so the logged config reflects what actually runs.
config.pop("n_epochs", None)
config.pop("batch_size", None)

print("Device available:", "cuda" if torch.cuda.is_available() else "cpu",
      "(note: myPPO does not move networks to GPU, so this run is CPU-bound)")
print("Config:", config)

env = make_dkc_env()
agent = PPO(env, **config)
os.makedirs("comparison_models", exist_ok=True)

try:
    agent.learn(totalTimesteps=TOTAL_STEPS)
finally:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = f"comparison_models/custom_ppo_diag_{stamp}.pth"
    agent.save(path)
    with open(f"comparison_models/custom_ppo_diag_{stamp}.json", "w") as f:
        json.dump({"total_steps": TOTAL_STEPS, "config": config,
                   "fixes": ["reward double-count removed", "deterministic eval",
                             "GAE dones/bootstrap/off-by-one"]}, f, indent=2)
    env.close()
