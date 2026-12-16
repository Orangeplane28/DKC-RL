#!/usr/bin/env python3
"""
Evaluate the newest SB3 run next to the newest custom PPO run with the same config and seed.
"""
import json

import experiment
from evaluate import evaluate


def find_pair():
    def settings(ckpt):
        cfg = json.loads((ckpt.parent / "config.json").read_text())
        return {k: v for k, v in cfg.items() if k != "name"}

    runs = experiment.ROOT / "runs"
    sb3 = max(runs.glob("*/final.zip"), key=lambda p: p.stat().st_mtime)
    custom = [p for p in runs.glob("*/final.pth") if settings(p) == settings(sb3)]
    if not custom:
        raise SystemExit(f"no custom PPO run has the same config as {sb3}")
    return max(custom, key=lambda p: p.stat().st_mtime), sb3


if __name__ == "__main__":
    evaluate(find_pair())
