#!/usr/bin/env python3
"""
Automated search for DK's x-position in SNES RAM.

Plays a fixed input script on the raw env (no wrappers), records all RAM every
frame, and ranks 8-bit and 16-bit (little-endian) addresses that behave like a
horizontal position:
  - constant while standing still (rules out timers / animation counters)
  - rising steadily while holding RIGHT
  - falling while holding LEFT
  - rising faster while running (RIGHT+Y) than walking

Usage:  python3 ram_search_x.py [routes/<route>.npy N]
        With a route, the script starts after its first N actions (e.g. once DK is lost).
Output: ranked candidate table, ram_trace.npz (full trace for follow-up),
        ram_search_*.png screenshots at phase boundaries to confirm DK moved.
"""
import sys

import cv2
import numpy as np
import retro

from ActionDWrapper import ActionDWrapper

GAME = "DonkeyKongCountry-Snes-v0"
STATE = "1Player.CongoJungle.JungleHijinks.Level1"

# (phase name, buttons held, frames)
SCRIPT = [
    ("preroll", [], 120),        # let the level intro settle; not scored
    ("idle1", [], 60),
    ("walk_right", ["RIGHT"], 90),
    ("idle2", [], 90),
    ("walk_left", ["LEFT"], 45),
    ("idle3", [], 90),
    ("run_right", ["RIGHT", "Y"], 45),
]

env = retro.make(game=GAME, state=STATE)
buttons = env.buttons  # SNES button order for the MultiBinary action

def action(held):
    a = np.zeros(len(buttons), dtype=np.int8)
    for b in held:
        a[buttons.index(b)] = 1
    return a

env.reset()
if len(sys.argv) > 2:
    discrete = ActionDWrapper(env)
    for a in np.load(sys.argv[1])[:int(sys.argv[2])]:
        env.step(discrete.action(int(a)))
rams, phase_of_frame, lives_seen = [], [], []
for name, held, n in SCRIPT:
    for _ in range(n):
        obs, _, term, trunc, info = env.step(action(held))
        lives_seen.append(info.get("lives"))
        if name != "preroll":  # not scored; skipping it keeps the trace ~25% smaller
            rams.append(env.get_ram().copy())
            phase_of_frame.append(name)
        if term or trunc:
            raise SystemExit(f"Episode ended during '{name}' - shorten that phase and rerun.")
    cv2.imwrite(f"ram_search_{name}.png", obs[..., ::-1])
env.close()

if len(set(l for l in lives_seen if l is not None)) > 1:
    print("WARNING: lives changed during the script - DK died; results after that point are unreliable.")

ram8 = np.array(rams, dtype=np.int32)                    # (frames, n_bytes)
ram16 = ram8[:, :-1] + 256 * ram8[:, 1:]                  # little-endian pairs
phases = np.array(phase_of_frame)
np.savez_compressed("ram_trace.npz", ram=ram8.astype(np.uint8), phases=phases)

def seg(arr, name):
    return arr[phases == name]

SETTLE = 30  # DK slides/decelerates after input is released; ignore the start of each idle phase

def score(arr, width):
    idle_const = ((np.ptp(seg(arr, "idle1")[SETTLE:], axis=0) == 0)
                  & (np.ptp(seg(arr, "idle2")[SETTLE:], axis=0) == 0)
                  & (np.ptp(seg(arr, "idle3")[SETTLE:], axis=0) == 0))
    start = seg(arr, "idle1")[0]

    wr = seg(arr, "walk_right")
    wr_delta = wr[-1] - wr[0]
    wr_monotone = (np.diff(wr, axis=0) >= 0).mean(0)

    wl = seg(arr, "walk_left")
    wl_delta = wl[-1] - wl[0]

    rr = seg(arr, "run_right")
    walk_rate = wr_delta / len(wr)
    run_rate = (rr[-1] - rr[0]) / len(rr)

    # run > walk is reported, not required: both phases start from rest, so acceleration muddies the average
    ok = idle_const & (wr_delta > 20) & (wr_monotone >= 0.95) & (wl_delta < 0)
    first_move = np.argmax(np.diff(wr, axis=0) != 0, axis=0)  # frame of first change within walk_right
    rows = []
    for addr in np.flatnonzero(ok):
        rows.append({
            "addr": addr, "width": width,
            "start": start[addr],
            "walk_rate": walk_rate[addr], "run_rate": run_rate[addr],
            "left_delta": wl_delta[addr], "first_move": first_move[addr],
            "monotone": wr_monotone[addr], "run_faster": bool(run_rate[addr] > walk_rate[addr]),
        })
    return rows

cands = score(ram16, 16) + score(ram8, 8)
# Walking speed in pixels/frame should be small; huge rates are usually a byte paired with the
# wrong neighbour. Rank those last rather than drop them (a fixed-point 8.8 position would also be large).
for r in cands:
    r["plausible"] = 0.25 <= r["walk_rate"] <= 16
cands.sort(key=lambda r: (not r["plausible"], not r["run_faster"], r["first_move"], -r["monotone"], -r["walk_rate"]))

print(f"\n{len(cands)} candidates (WRAM offset shown as $7E:xxxx)\n")
print(f"{'addr':>10} {'bits':>4} {'start':>6} {'walk/f':>7} {'run/f':>7} {'left Δ':>7} {'1st move':>8} {'monot':>6} {'run>walk':>8}")
for r in cands[:25]:
    print(f"  $7E:{r['addr']:04X} {r['width']:>4} {r['start']:>6} {r['walk_rate']:>7.2f} "
          f"{r['run_rate']:>7.2f} {r['left_delta']:>7} {r['first_move']:>8} {r['monotone']:>6.2f} {str(r['run_faster']):>8}")

print("""
How to read this:
  - Level x-position: starts moving at the earliest '1st move', keeps rising the whole walk,
    run/f clearly > walk/f. A 16-bit value is expected (levels are wider than 256 px).
  - Camera x: same shape but '1st move' later (camera waits until DK nears screen centre).
  - Screen-relative x (sprite on screen): rises, then stalls once the camera starts scrolling.
  - Diddy (follower) x: same as DK's but lagging a few frames.
Check ram_search_*.png to confirm DK actually moved in each phase.
""")
