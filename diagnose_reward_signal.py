"""
Diagnostic: is the reward signal actually meaningful?

Runs one short episode through the RAW retro env (bypassing TheRewards'
shaping wrapper) and logs, per step:
  - info["score"], info["lives"]  -> are these populated at all? (P2)
  - the native `reward` from env.step()                (checks L1: is this
    doubling up with your custom score_w * score_delta term, and does it spike
    on score byte-wraparound?)
  - a naive score-delta computed here independently, for comparison

Run from the repo root:
    python diagnose_reward_signal.py

Read the printed summary at the end before looking at the per-step log.
"""

import numpy as np
from makeenviornment import make_dkc_env  # your existing env factory

# Build the env WITHOUT the TheRewards wrapper if you can — if make_dkc_env
# always applies it, that's fine too, we still recover native reward from
# the info/step return; just note in your notes whether this run includes
# shaping or not.
env = make_dkc_env(render_mode=None)

obs, info = env.reset()
print("Keys in info dict after reset:", list(info.keys()))
print("score:", info.get("score"), " lives:", info.get("lives"))
print()

prev_score = info.get("score")
prev_lives = info.get("lives")

n_steps = 3000  # matches your current TimeLimit cap
score_history = []
reward_history = []
naive_delta_history = []
lives_history = []

action_space_n = env.action_space.n

for t in range(n_steps):
    # Bias slightly toward RIGHT-ish actions if you know the action mapping,
    # otherwise pure random is fine for this diagnostic -- we're checking
    # whether the *signal* moves, not whether the agent plays well.
    action = env.action_space.sample()

    obs, reward, terminated, truncated, info = env.step(action)

    score = info.get("score")
    lives = info.get("lives")

    naive_delta = None
    if score is not None and prev_score is not None:
        naive_delta = score - prev_score

    score_history.append(score)
    reward_history.append(reward)
    naive_delta_history.append(naive_delta)
    lives_history.append(lives)

    # Flag anything suspicious as it happens
    if naive_delta is not None and naive_delta < -50:
        print(f"[t={t}] LARGE NEGATIVE score jump: {prev_score} -> {score} "
              f"(delta={naive_delta}) -- possible byte wraparound")

    if lives is not None and prev_lives is not None and lives != prev_lives:
        print(f"[t={t}] lives changed: {prev_lives} -> {lives}")

    prev_score = score
    prev_lives = lives

    if terminated or truncated:
        print(f"[t={t}] episode ended (terminated={terminated}, truncated={truncated})")
        break

env.close()

# --- Summary ---
scores = [s for s in score_history if s is not None]
rewards = [r for r in reward_history if r is not None]
deltas = [d for d in naive_delta_history if d is not None]

print("\n===== SUMMARY =====")
print(f"Steps run: {len(score_history)}")
print(f"info['score'] populated on {len(scores)}/{len(score_history)} steps")
print(f"info['lives'] populated on {sum(1 for l in lives_history if l is not None)}/{len(lives_history)} steps")

if scores:
    print(f"score range observed: [{min(scores)}, {max(scores)}]")
    print(f"unique score values seen: {len(set(scores))}")
else:
    print("!!! score was NEVER populated -- reward shaping's score term is a no-op (P2 confirmed) !!!")

if rewards:
    print(f"native env reward range: [{min(rewards):.4f}, {max(rewards):.4f}]")
    print(f"native env reward sum over episode: {sum(rewards):.4f}")
    print(f"native env reward: fraction of nonzero steps: {sum(1 for r in rewards if r != 0)/len(rewards):.3f}")

if deltas:
    big_negative = [d for d in deltas if d < -50]
    print(f"naive score deltas < -50 (possible wraparound events): {len(big_negative)}")
    if big_negative:
        print(f"  example values: {big_negative[:10]}")

print("\nNext: compare 'native env reward sum' above against what TheRewards' "
      "score_w * score_delta term would have produced for the same run. If "
      "they're both large and same-signed, that's L1 (double counting) "
      "confirmed. If info['score'] was never populated, that's P2 confirmed "
      "and the entire score-based shaping term has been a no-op.")
