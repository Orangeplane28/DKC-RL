#!/usr/bin/env python3
"""
Trains the section reward with the fixed x (sectv2, 3 seeds), then evaluates it next to the existing base and sect runs:
  python phase5.py [--steps 1000000] [--episodes 31] [--out .] [--prefix phase5b]
Finished runs are skipped, so after a crash just start it again. Writes to <out>/runs and <out>/results/<prefix>_*.
"""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).parent
SECTION_REWARD = {"base": 0, "sect": 6, "sectv2": 6}
LABELS = {"base": "baseline", "sect": "section reward (DK x)", "sectv2": "section reward (fixed x)"}
COLORS = {"base": "#257de0", "sect": "#f47230", "sectv2": "#1b9e77"}
SEEDS = (0, 1, 2)
MODES = ("stochastic", "deterministic")


def train_all(runs, steps):
    ckpts, shared = {}, None
    for seed in SEEDS:
        for cond, section_reward in SECTION_REWARD.items():
            name = f"{cond}_s{seed}"
            #base and sect can't be retrained here: sect used the old DK-only x
            if cond == "sectv2" and not list(runs.glob(f"{name}_*/final.pth")):
                #one process per run, so its memory is freed before the next one starts
                subprocess.run([sys.executable, "THETRAINING.py", f"name={name}", f"seed={seed}", f"total_steps={steps}",
                                f"reward.section_reward={section_reward}"], cwd=REPO, env={**os.environ, "RUNS_DIR": str(runs)}, check=True)
            ckpts[name] = max(runs.glob(f"{name}_*/final.pth"))
            cfg = json.loads((ckpts[name].parent / "config.json").read_text())
            if (cfg.pop("name"), cfg.pop("seed"), cfg["reward"].pop("section_reward"), cfg["total_steps"]) != (name, seed, section_reward, steps) \
                    or cfg != (shared or cfg):
                raise SystemExit(f"{ckpts[name]} was trained with different settings")
            shared = cfg
    return ckpts


def stats(episodes):
    x = [ep["furthest_x"] for ep in episodes]
    return {"mean": np.mean(x), "median": np.median(x), "std": np.std(x), "deaths": sum(ep["died"] for ep in episodes),
            "completions": sum(ep["completed"] for ep in episodes), "episodes": len(episodes)}


def summarize(ckpts):
    evals = {name: json.loads(ckpt.with_name("final_eval.json").read_text()) for name, ckpt in ckpts.items()}
    summary = {"checkpoints": {name: str(ckpt) for name, ckpt in ckpts.items()},
               "commits": {name: (ckpt.parent / "commit.txt").read_text().strip() for name, ckpt in ckpts.items()},
               "random": stats(evals["base_s0"]["random"]["episodes"])}
    for mode in MODES:
        runs = {name: stats(ev[mode]["episodes"]) for name, ev in evals.items()}
        conditions = {}
        for cond in SECTION_REWARD:
            names = [f"{cond}_s{seed}" for seed in SEEDS]
            conditions[cond] = stats([ep for name in names for ep in evals[name][mode]["episodes"]])
            conditions[cond]["seed_std"] = np.std([runs[name]["mean"] for name in names], ddof=1)
        summary[mode] = {"runs": runs, "conditions": conditions}
    return evals, summary


def table(summary):
    def row(name, mode, s):
        seed_std = f"{s['seed_std']:.0f}" if "seed_std" in s else ""
        return (f"| {name} | {mode} | {s['mean']:.0f} | {s['median']:.0f} | {s['std']:.0f} | {seed_std} "
                f"| {s['deaths']}/{s['episodes']} | {s['completions']}/{s['episodes']} |")

    lines = ["| run | policy | mean x | median x | std (episodes) | std (seed means) | deaths | completions |",
             "|---|---|---|---|---|---|---|---|", row("random", "", summary["random"])]
    for mode in MODES:
        lines += [row(name, mode, s) for name, s in summary[mode]["runs"].items()]
        lines += [row(f"**{LABELS[cond]}**", mode, s) for cond, s in summary[mode]["conditions"].items()]
    return "\n".join(lines) + "\n"


def plot(evals, summary, path):
    rng = np.random.default_rng(0)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True, layout="constrained")
    for ax, mode in zip(axes, MODES):
        ticks = []
        for i, cond in enumerate(SECTION_REWARD):
            for j, seed in enumerate(SEEDS):
                name, pos = f"{cond}_s{seed}", i + (j - 1) * 0.25
                x = [ep["furthest_x"] for ep in evals[name][mode]["episodes"]]
                ax.scatter(pos + rng.uniform(-0.07, 0.07, len(x)), x, s=16, color=COLORS[cond], alpha=0.35, linewidths=0)
                ax.hlines(summary[mode]["runs"][name]["mean"], pos - 0.1, pos + 0.1, color="#191919", linewidth=2)
            s = summary[mode]["conditions"][cond]
            ticks.append(f"{LABELS[cond]}\n{s['mean']:.0f} ± {s['seed_std']:.0f}")
        random = summary["random"]["mean"]
        ax.axhline(random, color="#666666", linestyle="--", linewidth=1, zorder=0)
        ax.annotate(f"random {random:.0f}", (1, random), xycoords=("axes fraction", "data"), xytext=(-4, 4),
                    textcoords="offset points", ha="right", color="#666666", fontsize=9)
        ax.set_xticks(range(len(ticks)), ticks)
        ax.set_xlim(-0.5, len(ticks) - 0.1)
        ax.set_title(f"{mode} policy", fontsize=11)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("furthest x")
    axes[0].set_ylim(bottom=0)
    fig.supxlabel("dots: episodes, one column per seed; black lines: seed means; numbers: mean ± std of the seed means",
                  fontsize=9, color="#666666")
    fig.savefig(path, dpi=150)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=1000000)
    parser.add_argument("--episodes", type=int, default=31)
    parser.add_argument("--out", type=Path, default=REPO)
    parser.add_argument("--prefix", default="phase5b")
    args = parser.parse_args()
    out = args.out.resolve()

    ckpts = train_all(out / "runs", args.steps)
    subprocess.run([sys.executable, "evaluate.py", *map(str, ckpts.values()), "--episodes", str(args.episodes), "--video"], cwd=REPO, check=True)
    evals, summary = summarize(ckpts)
    results = out / "results"
    results.mkdir(exist_ok=True)
    (results / f"{args.prefix}_summary.json").write_text(json.dumps(summary, indent=2))
    (results / f"{args.prefix}_table.md").write_text(table(summary))
    plot(evals, summary, results / f"{args.prefix}_furthest_x.png")
    print(table(summary))
