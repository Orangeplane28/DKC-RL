#!/usr/bin/env python3
"""
What did the diagnostic run actually learn? Compares the checkpoint against a
uniform-random policy on the same env, logging behaviour, not just reward.

Usage:  python3 eval_diag.py comparison_models/custom_ppo_diag_20260930_100605.pth
"""
import sys
from collections import Counter

import numpy as np
import torch

from makeenviornment import make_dkc_env
from myPPO import PPO

ACTIONS = ["noop", "RIGHT", "LEFT", "B(jump)", "RIGHT+B", "Y(roll)", "RIGHT+Y"]
N_EPISODES = 5


def run_episode(env, policy):
    obs, info = env.reset()
    counts = Counter()
    total, length, max_score = 0.0, 0, 0
    while True:
        action = policy(obs)
        obs, reward, terminated, truncated, info = env.step(action)
        counts[action] += 1
        total += reward
        length += 1
        max_score = max(max_score, info.get("score", 0))
        if terminated or truncated:
            break
    return {
        "reward": total, "length": length, "died": bool(terminated and not truncated),
        "max_score": max_score, "counts": counts,
    }


def summarize(name, results):
    rews = [r["reward"] for r in results]
    lens = [r["length"] for r in results]
    all_counts = sum((r["counts"] for r in results), Counter())
    n_steps = sum(all_counts.values())
    print(f"\n=== {name} ({len(results)} episodes) ===")
    print(f"  reward:     mean {np.mean(rews):9.2f}   std {np.std(rews):8.2f}")
    print(f"  length:     mean {np.mean(lens):9.1f}   (3000 = hit TimeLimit)")
    print(f"  died:       {sum(r['died'] for r in results)}/{len(results)} episodes")
    print(f"  max score:  {[r['max_score'] for r in results]}")
    print("  action mix: " + ", ".join(
        f"{ACTIONS[a]} {100 * all_counts[a] / n_steps:.0f}%" for a in range(len(ACTIONS))))


def main():
    ckpt = sys.argv[1]
    env = make_dkc_env()
    agent = PPO(env)
    agent.load(ckpt)
    agent.actor.eval()

    def trained(deterministic):
        def act(obs):
            with torch.no_grad():
                return agent.get_action(obs, deterministic=deterministic)[0]
        return act

    random_policy = lambda obs: env.action_space.sample()

    # Deterministic policy on a fixed start state is one repeated trajectory, so 1 episode is enough.
    summarize("trained, deterministic", [run_episode(env, trained(True))])
    summarize("trained, stochastic", [run_episode(env, trained(False)) for _ in range(N_EPISODES)])
    summarize("random baseline", [run_episode(env, random_policy) for _ in range(N_EPISODES)])
    env.close()


if __name__ == "__main__":
    main()
