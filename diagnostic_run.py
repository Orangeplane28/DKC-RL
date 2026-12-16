#!/usr/bin/env python3
"""
THETRAINING.py with 200k steps, to check that the PPO dynamics are sane. Same overrides:
  python diagnostic_run.py name=lr_low ppo.lr=3e-5
"""
import sys

from experiment import load_config
from THETRAINING import train_custom_ppo

train_custom_ppo(load_config(["total_steps=200000", *sys.argv[1:]]))
