#!/usr/bin/env python3
"""
Validate x-position candidates over long routes before using any of them in a reward.

Routes:
  scripted  - hold RIGHT+Y (run), tap B (jump) periodically; up to MAX_FRAMES
  agent     - your trained checkpoint, deterministic (for each .pth path given)
  <route>   - a recorded list of discrete actions (for each .npy path given, e.g. routes/*.npy)

For each candidate it reports range, biggest single-frame jump, and how many frames
jumped more than JUMP_LIMIT px (wrap / reset / teleport). It also writes a CSV trace and
screenshots every SHOT_EVERY frames with the values printed on them, so you can check
by eye that the numbers grow as DK visibly advances.

Usage:  python3 validate.py [runs/<run>/final.pth] [routes/<route>.npy ...]
"""
import csv
import os
import sys

import cv2
import numpy as np
import retro

from ActionDWrapper import ActionDWrapper

GAME = "DonkeyKongCountry-Snes-v0"
STATE = "1Player.CongoJungle.JungleHijinks.Level1"
CANDIDATES = {            # name: (address, bits)
    "0B1B": (0x0B1B, 16),  # DK's level-x; freezes once DK is lost
    "0FC3": (0x0FC3, 16),  # identical copy of 0B1B in the first search
    "00C5": (0x00C5, 16),  # Diddy: follows DK ~14 px behind, leads once DK is lost
    "00A4": (0x00A4, 8),   # coarse tile counter (fallback)
    "0056": (0x0056, 16),  # camera / background layer?
    "0B8E": (0x0B8E, 8),   # 1 on the map screen (after the exit or a lost life), else 0
    "056F": (0x056F, 8),   # lead Kong: 1 DK, 2 Diddy; changes when the lead Kong is lost
}
MAX_FRAMES = 3000
SHOT_EVERY = 100
JUMP_LIMIT = 16            # px per frame; DK's top speed is a few px/frame
OUT = "x_validation"


def read(ram):
    out = {}
    for name, (a, bits) in CANDIDATES.items():
        out[name] = int(ram[a]) + (256 * int(ram[a + 1]) if bits == 16 else 0)
    return out


def annotate(frame, frame_idx, vals, lives):
    img = cv2.resize(frame[..., ::-1], None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
    text = f"f{frame_idx} lives={lives} " + " ".join(f"{k}={v}" for k, v in vals.items())
    cv2.putText(img, text, (5, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3)
    cv2.putText(img, text, (5, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
    return img


def run_route(route, step_fn, reset_fn, get_ram):
    os.makedirs(OUT, exist_ok=True)
    frame = reset_fn()
    rows = []
    for t in range(MAX_FRAMES):
        frame, info, done = step_fn(t)
        vals = read(get_ram())
        lives = info.get("lives")
        rows.append({"frame": t, "lives": lives, **vals})
        if t % SHOT_EVERY == 0 or done:
            cv2.imwrite(f"{OUT}/{route}_f{t:04d}.png", annotate(frame, t, vals, lives))
        if done:
            break

    with open(f"{OUT}/{route}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)

    lives = [r["lives"] for r in rows]
    death_frames = [i for i in range(1, len(lives)) if lives[i] is not None and lives[i - 1] is not None and lives[i] < lives[i - 1]]
    print(f"\n=== route: {route}  ({len(rows)} frames, lives lost at frames {death_frames or 'none'}) ===")
    print(f"  {'cand':>5} {'start':>6} {'min':>6} {'max':>6} {'final':>6} {'max|Δ|/f':>9} {'#jumps>' + str(JUMP_LIMIT):>9}  jump frames")
    for name in CANDIDATES:
        v = np.array([r[name] for r in rows])
        d = np.abs(np.diff(v))
        jumps = np.flatnonzero(d > JUMP_LIMIT) + 1
        print(f"  {name:>5} {v[0]:>6} {v.min():>6} {v.max():>6} {v[-1]:>6} {d.max():>9} {len(jumps):>9}  {[int(j) for j in jumps[:6]]}")
    lead, follow = np.array([r["0B1B"] for r in rows]), np.array([r["00C5"] for r in rows])
    print(f"  0B1B - 00C5 gap: mean {np.mean(lead - follow):.1f}, min {np.min(lead - follow)}, max {np.max(lead - follow)}")
    on_map = [r["frame"] for r in rows if r["0B8E"]]
    print(f"  0B8E set at frames {on_map[0]}-{on_map[-1]} ({len(on_map)} frames)" if on_map else "  0B8E never set")


def scripted():
    env = retro.make(game=GAME, state=STATE)
    btn = env.buttons

    def act(t):
        a = np.zeros(len(btn), dtype=np.int8)
        a[btn.index("RIGHT")] = 1
        a[btn.index("Y")] = 1
        if t % 45 < 10:
            a[btn.index("B")] = 1
        obs, _, term, trunc, info = env.step(a)
        return obs, info, term or trunc

    def reset():
        obs, _ = env.reset()
        return obs

    run_route("scripted", act, reset, env.get_ram)
    env.close()


def agent(ckpt):
    import torch
    from makeenviornment import make_dkc_env
    from myPPO import PPO, action_count

    env = make_dkc_env(n_actions=action_count(ckpt))
    ppo = PPO(env)
    ppo.load(ckpt)
    ppo.actor.eval()
    state = {}

    def reset():
        state["obs"], _ = env.reset()
        return env.unwrapped.get_screen()

    def act(t):
        with torch.no_grad():
            a, _ = ppo.get_action(state["obs"], deterministic=True)
        state["obs"], _, term, trunc, info = env.step(a)
        return env.unwrapped.get_screen(), info, term or trunc

    run_route("agent", act, reset, env.unwrapped.get_ram)
    env.close()


def replay(path):
    env = ActionDWrapper(retro.make(game=GAME, state=STATE))
    actions = np.load(path)

    def reset():
        return env.reset()[0]

    def act(t):
        obs, _, term, trunc, info = env.step(int(actions[t]))
        return obs, info, term or trunc or t + 1 == len(actions)

    run_route(os.path.basename(path)[:-4], act, reset, env.unwrapped.get_ram)
    env.close()


if __name__ == "__main__":
    scripted()
    for path in sys.argv[1:]:
        agent(path) if path.endswith(".pth") else replay(path)
    print(f"\nScreenshots + CSVs in {OUT}/. Check: does 00C5 rise as the lead Kong visibly advances, "
          "also after DK is lost? Any jumps other than at deaths? Is 0B8E set only on the map?")

