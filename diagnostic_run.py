#!/usr/bin/env python3
"""
Short diagnostic run (~200k steps). Same setup as THETRAINING.py, only the step
count and save paths differ. Question it answers: are the PPO dynamics sane
(critic loss settling, KL controlled)? Level progress needs eval, not this.

Before running:  mv logs logs_pre_fix   (myPPO writes to logs/ unconditionally)
Watch with:      tensorboard --logdir logs
"""
import json
import os
from datetime import datetime

from makeenviornment import make_dkc_env
from myPPO import PPO

TOTAL_STEPS = 200_000

with open("best_hyperparameters.json") as f:
    config = json.load(f)

print("Config:", config)

env = make_dkc_env()
agent = PPO(env, **config)
print("Device:", agent.device)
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
                             "GAE dones/bootstrap/off-by-one", "section reward",
                             "critic trained on raw returns", "KL stop ends all epochs"]}, f, indent=2)
    env.close()
