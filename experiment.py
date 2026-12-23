import json
import os
import subprocess
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).parent


def load_config(overrides=()):
    """config.json with overrides such as "ppo.lr=3e-5" or "seed=1"."""
    cfg = json.loads((ROOT / "config.json").read_text())
    for item in overrides:
        key, value = item.split("=", 1)
        *sections, last = key.split(".")
        target = cfg
        for s in sections:
            target = target[s]
        target[last] = json.loads(value) if isinstance(target[last], bool) else type(target[last])(value)  #bool("false") is True
    return cfg


def seed_all(seed, env):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    env.reset(seed=seed)
    env.action_space.seed(seed)


def make_run_dir(cfg):
    run_dir = Path(os.environ.get("RUNS_DIR", ROOT / "runs")) / f"{cfg['name']}_{datetime.now():%Y%m%d_%H%M%S}"
    run_dir.mkdir(parents=True)
    (run_dir / "config.json").write_text(json.dumps(cfg, indent=2))
    commit = subprocess.check_output(["git", "describe", "--always", "--dirty", "--abbrev=40", "--exclude=*"], cwd=ROOT, text=True)
    (run_dir / "commit.txt").write_text(commit)
    return run_dir
