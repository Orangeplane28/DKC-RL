#!/usr/bin/env python3
"""
Furthest x of any number of checkpoints next to a random policy, all measured the same way:
  python evaluate.py runs/*/final.pth [--episodes 31] [--seed 0] [--video]
Episode i starts with i % 31 no-ops, so 31 deterministic episodes cover every 0-30 start once.
Custom PPO (.pth) and SB3 (.zip) both work. Writes <checkpoint>_eval.json next to each one.
"""
import argparse
import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import torch
from stable_baselines3 import PPO as SB3_PPO

from experiment import load_config, seed_all
from makeenviornment import make_dkc_env
from myPPO import PPO

ACTIONS = ["noop", "RIGHT", "LEFT", "B", "RIGHT+B", "Y", "RIGHT+Y"]


def load_policy(ckpt, env):
    if ckpt.suffix == ".zip":
        model = SB3_PPO.load(ckpt)
        return lambda obs, deterministic: int(model.predict(obs.squeeze(-1), deterministic=deterministic)[0])
    agent = PPO(env)
    agent.load(ckpt)
    return lambda obs, deterministic: agent.get_action(obs, deterministic)[0]


@torch.no_grad()
def run_episode(env, policy, noops, video=None):
    obs, _ = env.reset()
    actions = Counter()
    total, length, x, done = 0.0, 0, 0, False
    while not done:
        if length < noops:
            action = 0
        else:
            action = int(policy(obs))
            actions[ACTIONS[action]] += 1
        obs, rew, died, truncated, info = env.step(action)
        prev_x, x = x, info["x"]
        completed = not died and prev_x - x > 4000  #leaving the level (x >= 4400) for the map resets x, the episode itself goes on
        done = died or truncated or completed
        total += rew
        length += 1
        if video:
            video.write(cv2.cvtColor(env.unwrapped.get_screen(), cv2.COLOR_RGB2BGR))
    return {"noops": noops, "furthest_x": info["best_x"], "length": length, "return": total,
            "died": bool(died), "completed": completed, "actions": dict(actions)}


def summarize(episodes):
    x = [ep["furthest_x"] for ep in episodes]
    actions = sum((Counter(ep["actions"]) for ep in episodes), Counter())
    return {
        "furthest_x": {"mean": np.mean(x), "median": np.median(x), "std": np.std(x), "min": min(x), "max": max(x)},
        "length": np.mean([ep["length"] for ep in episodes]),
        "return": np.mean([ep["return"] for ep in episodes]),
        "deaths": sum(ep["died"] for ep in episodes),
        "completions": sum(ep["completed"] for ep in episodes),
        "action_mix": {a: actions[a] / actions.total() for a in ACTIONS},
        "episodes": episodes,
    }


def print_row(name, s):
    x = s["furthest_x"]
    top = ", ".join(f"{a} {share:.0%}" for a, share in Counter(s["action_mix"]).most_common(3))
    print(f"{name:<14} {x['mean']:>6.0f} {x['median']:>6.0f} {x['std']:>5.0f} {x['min']:>5} {x['max']:>5} "
          f"{s['length']:>7.0f} {s['deaths']:>6} {s['completions']:>5}  {top}", flush=True)


def evaluate(ckpts, episodes=31, seed=0, video=False):
    cfg = load_config()
    env = make_dkc_env(**cfg["env"], **cfg["reward"])

    def measure(policy, writer=None):
        seed_all(seed, env)
        return summarize([run_episode(env, policy, ep % 31, writer if ep == 0 else None) for ep in range(episodes)])

    print(f"furthest x over {episodes} episodes each")
    print(f"{'policy':<14} {'mean':>6} {'median':>6} {'std':>5} {'min':>5} {'max':>5} {'length':>7} {'deaths':>6} {'compl':>5}  top actions")
    random = measure(lambda obs: env.action_space.sample())
    print_row("random", random)
    for ckpt in map(Path, ckpts):
        policy = load_policy(ckpt, env)
        writer = cv2.VideoWriter(str(ckpt.with_suffix(".mp4")), cv2.VideoWriter_fourcc(*"mp4v"), 60, (256, 224)) if video else None
        results = {"seed": seed, "env": cfg["env"], "reward": cfg["reward"], "random": random}
        print(ckpt)
        for mode in ("stochastic", "deterministic"):
            det = mode == "deterministic"
            results[mode] = measure(lambda obs: policy(obs, det), writer if det else None)
            print_row(f"  {mode}", results[mode])
        if writer:
            writer.release()
        ckpt.with_name(ckpt.stem + "_eval.json").write_text(json.dumps(results, indent=2))
    env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("ckpts", nargs="*")
    parser.add_argument("--episodes", type=int, default=31)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--video", action="store_true")
    evaluate(**vars(parser.parse_args()))
