# DKC-RL

PPO agent for Donkey Kong Country (SNES), Jungle Hijinxs Level 1, via stable-retro + Gymnasium.
Goal: a small controlled study of reward design and exploration in a sparse-reward platformer, presentable as a portfolio/research project. Not just "PPO plays DKC".
Research question: does a RAM-based progress reward fix PPO's exploration failure on Level 1, and what does the agent exploit under each reward?
Success metric: evaluation furthest x (and deaths, completion) across 3+ seeds, baseline vs intervention, with replays.
Owner knows undergrad CS, linear algebra, probability and intro RL. Priority is working code; keep explanations short.

## How to work in this repo
- Read the relevant code and trace its callers before changing anything. Check the code, not this file, when they disagree, and tell me.
- Work in the phases below. Stop after each phase: show the diff and test output, wait for my OK.
- Minimal diffs. Don't touch unrelated code.
- Code style: write like a careful human, not like generated code. Compact and tidy; match the existing style and naming.
  - Almost no comments. Add one only where the why isn't obvious from the code (e.g. an RL subtlety), one line max. No comments restating what a line does, no section banners, no "FIX:"/"NEW:" tags.
  - No docstrings on small functions, no defensive checks for impossible cases, no try/except that hides errors, no print-heavy logging, no emojis.
  - No new helper functions, classes or files unless they remove real duplication.
- Remove the stale "FIX:" comment tags left in myPPO.py when you next edit it.
- Before a significant change say: what's wrong, why it matters, the fix, files affected, side effects.
- Never delete, rewrite git history, force-push or change repo visibility without my explicit OK.
- Commit, but never `git push`. I push myself.
- Don't start training runs longer than ~5 minutes; give me the command instead.
- Fix root causes, don't suppress errors. Distinguish confirmed facts from hypotheses.
- Always `source .venv/bin/activate` (dot-venv) and run scripts from the repo root.

## Experiment rules
- One change per experiment. Compare runs by **evaluation furthest x**, never by training reward (reward definitions have changed between runs, so returns aren't comparable).
- No conclusions from one seed. Report seeds, episodes, env steps and spread.
- Custom PPO vs SB3 only counts if env, preprocessing, actions, reward, horizon, steps and eval protocol are identical.
- RAM is used for reward and evaluation only, never as policy input (observations stay pixels).
- The emulator is deterministic and every episode starts from the same state, so N deterministic eval episodes are one trajectory. Evaluate with stochastic episodes and/or deterministic episodes after a random 0–30 no-op start.
- Baseline = same config with `section_reward = 0`, so the comparison differs in one setting only.
- Compute: an RTX 3070 Ti (laptop) is visible to PyTorch in WSL and custom PPO uses it (`agent.device`). Short benchmark: ~160 steps/s on GPU vs ~125 on CPU (200k steps ≈ 20 min); the one-env rollout is the bottleneck.

## Pipeline (confirmed in code)
`makeenviornment.make_dkc_env()`:
`retro.make("DonkeyKongCountry-Snes-v0")` (the `-v0` is required; `state=` is set explicitly to Level 1)
→ `ActionDWrapper` (Discrete 7: noop, RIGHT, LEFT, B=jump, RIGHT+B, Y=run/roll, RIGHT+Y)
→ `PreprocessFrame` (gray 84×84×1) → `FrameStackObservation(4)` → `TimeLimit(3000)` → `TheRewards`.
- No frame skip: one step = one emulator frame (1/60 s).
- `myPPO.py`: separate actor/critic Nature-CNNs (`cnn.py`), GAE, clipped surrogate, entropy bonus, MSE value loss, grad clip 0.5, linear LR anneal, KL early stop.
- Entry points: `THETRAINING.py` (custom PPO, 10M), `diagnostic_run.py` (custom PPO, 200k), `SB3Training.py` (SB3 with the same config and overrides), `hyperparameter_tuning.py` (Ray Tune + Optuna, writes `config_tuned.json` in `config.json` layout).
- Eval/analysis: `evaluate.py` (the eval protocol: random vs stochastic vs deterministic, any number of `.pth`/`.zip`), `compare.py` (`evaluate.py` on the newest SB3 run and the custom run with the same config and seed), `phase5.py` (baseline vs section reward: six 1M runs, evaluation, table and plot in `results/`; restartable), `validate.py` (RAM checks), `save.py`/`replay_saved.py` (recordings).
- Setup on a fresh machine: `pip install -r requirements.txt`, then once `python -m retro.import roms/`. Dev extras (tests, tuning, recording): `requirementstest.txt`.

## Reward (`TheRewards.py`)
- score (= bananas) delta × 10, wraparound guarded
- death (lives drop) −150, and the episode ends
- LEFT −0.5; time −0.05/step; idle −0.05/step after 180 steps without score
- section progress: +6 the first time DK reaches each new 40-px stretch of level x, max one per step
- completing the level ends the episode as a true terminal (`info["completed"]`), no bonus
- Native retro reward is not added (it was double-counted before).
- Known flaw: when not progressing, per-step penalties (~−0.1) make dying before ~1,500 steps cheaper than surviving. Not yet fixed.
- Known gap: the first hit only loses the partner Kong, which `lives` doesn't register, so it's free.

## RAM addresses (found with ram_search_x.py, checked with validate.py)
- `$7E:0B1B` 16-bit little-endian: DK level x. Clean within an episode; zeroed while the level reloads after a death (episodes end before that).
- `$7E:00A4` 8-bit: coarse scroll/tile counter, ~64 px per step. Fallback progress signal.
- `$7E:00C5`: follower Kong x (~15 px behind). `$01F2`: facing flag. `$28xx`/`$40xx` mirror `$00xx`/`$18xx`.
- Level exit: x drops from 4,430-4,900 to ~0-104 in one step without a life lost (map screen, Ropey Rampage unlocked). Found with a save-state search, used by `TheRewards` to detect completion. x can also jump ~140 px forward inside the level (seen at 2163).
- Side rooms have their own x range: Kong's Banana Hoard (walk LEFT from the start) reads ~45,300, and a training run saw ~27,900 (room not identified). `TheRewards` holds the last level x while x > 10000; before that fix, leaving such a room counted as completing the level.
- Known limitation: the 10,000 threshold only covers the rooms seen so far (27,900 and up). A bonus room reading below 10,000 wouldn't be caught: its x would count as level progress, and leaving it could count as completing the level (any drop of more than 4,000).
- Read via `self.env.unwrapped.get_ram()`; combine as `low + 256 * high`.

## State as of 2026-12-16
Done (locally; GitHub's last commit is 2026-09-20 and has none of this):
- Reward double count removed; `get_action(deterministic=...)`; `compare.py` evaluates both agents deterministically.
- GAE: `ep_dones` appended after the step; truncated episodes bootstrap with V(final obs); mid-episode mask uses `ep_dones[t]` (was `t+1`). Hand-checked.
- Game id `-v0`; unused `torchvision` import removed; requirements files; .gitignore (checkpoints, logs, episodes; since Phase 1 also the ROM, `*.bk2` and RAM-tool outputs).
- 200k diagnostic run (`comparison_models/custom_ppo_diag_20260930_100605.pth`): learned to avoid LEFT, runs right x 54→450, dies at the first enemy.
- Phase 1: section reward works in the real env; **not yet trained with**. `training.py` deleted, ROM and `.bk2` untracked.
- Phase 2: all listed PPO/tuner bugs fixed, tests in `tests/` (run `pytest`). Every checkpoint so far predates these fixes. Critic loss is now on the reward scale (hundreds), not comparable with old logs.
- Phase 3: `config.json` holds every setting; `THETRAINING.py`, `diagnostic_run.py` and the tuner read it, with command-line overrides (`name=baseline_s1 seed=1 reward.section_reward=0`). numpy, torch and env are seeded. Runs write config, commit, TensorBoard logs and checkpoints to `runs/<name>_<timestamp>/` (put the seed in the name). Logged: explained variance, clip fraction, furthest x (max and mean) and each reward component. Checked with two iterations on the real emulator.

- Phase 4: `evaluate.py`, `compare.py` and SB3 share config, reward and protocol: 31 episodes per policy, episode i starts with i no-ops, so the deterministic policy is measured on every 0-30 start. JSON (and `--video` mp4) goes next to the checkpoint.

Does training make progress worse than random? Old 200k checkpoint, furthest x over 31 episodes each (one training seed, pre-Phase 2 code):

| policy | mean | median | std | max | deaths |
|---|---|---|---|---|---|
| random | 1181 | 1160 | 429 | 2605 | 27 |
| stochastic | 1127 | 1245 | 336 | 1566 | 31 |
| deterministic | 514 | 450 | 245 | 1449 | 29 |

- Sampled, it is no better than random. Its argmax policy is much worse: it ends at exactly x = 450 from 29 of 31 starts. So the old "450 vs ~1,200" gap was mostly deterministic vs stochastic.
- The bar for any trained agent is the random row, not x = 54.

Learning-rate check, post-Phase 2 code, 200k steps, one seed each, same protocol:

| run | policy | mean | median | std | max | deaths |
|---|---|---|---|---|---|---|
| `lr2.5e-4_s0` | stochastic | 1340 | 1305 | 803 | 3266 | 31 |
| `lr2.5e-4_s0` | deterministic | 946 | 861 | 260 | 1740 | 31 |
| `lr3e-5_s0` | stochastic | 1282 | 1281 | 531 | 3130 | 31 |
| `lr3e-5_s0` | deterministic | 891 | 891 | 0 | 891 | 31 |

- Tied on furthest x: both stochastic means are within noise of random (1181) at 200k steps.
- Both deterministic policies die at x = 860-890: 3e-5 at 891 from every start, 2.5e-4 at 861 from 28 of 31 (the other three reach 1739-1740).
- Explained variance rises above 0 for both, to about 0.6-0.7 by the end, so the critic learns.
- `ppo.lr` is now 2.5e-4, the standard value.
- These runs predate the side-room fix. Their eval episodes never entered one (max x 3266), but 2 of the 76 training iterations of `lr2.5e-4_s0` did.

Open problems:
- The GitHub repo was public with `roms/DonkeyKongCountry.sfc` in history (owner is making it private). Purge history only on my explicit request, before any public release.

## Plan

### Phase 1: runnable and committed
1. Fix `TheRewards.py` (currently fails to import). Four problems:
   - Lines 17, 18, 28, 56 are indented with tabs, the rest with spaces → `TabError`. Convert to spaces.
   - `__init__` stores the address as `self.x_pos = 0x0B1B` but `_x()` reads `self.x_addr`. Use `self.x_addr` in both.
   - `reset()` sets `self.x_pos = None` instead of clearing state. It must reset `self.next_section = None` and `self.x_best = None`.
   - `_x()` is never called, so there is no progress reward. Add parameters `section_px=40, section_reward=6.0` to `__init__`, and after the backwards-penalty block add:
     ```python
     #pays once per new section_px stretch; at most one per step guards against bad RAM reads
     x = self._x()
     if self.next_section is None:
         self.next_section = (x // self.section_px + 1) * self.section_px
         self.x_best = x
     if x >= self.next_section:
         total += self.section_reward
         self.next_section = (x // self.section_px + 1) * self.section_px
     self.x_best = max(self.x_best, x)
     info["x"], info["best_x"] = x, self.x_best
     ```
     It must go after the score block, because that block assigns `total = ...` instead of adding. Leave all other terms unchanged (no native reward added).
   - Check: `python3 -c "from makeenviornment import make_dkc_env; e=make_dkc_env(); e.reset(); print(e.step(1)[4]['x'])"` prints ~54.
2. Delete `training.py` after checking nothing imports it.
3. Confirm ROM and `*.bk2` are untracked (`git ls-files`); `git rm --cached` if not.
4. Commit in logical pieces (PPO fixes / reward / RAM tools / eval scripts / cleanup). Don't push; tell me when it's ready and I'll push.

### Phase 2: known bugs, one commit each, plus tests
- **Value targets use normalized advantages** (`Ak` is standardized, then `batch_retn = Ak + V`), so the critic is trained toward V + unit-scale noise instead of returns, which also corrupts the truncation bootstrap. Compute `returns = A_raw + V` first; normalize only the advantages used in the policy loss. Highest priority: affects every past run. (`compute_retn`'s output is then overwritten unused; remove or use.)
- `myPPO.learn` checkpoints only when `timesN % 500000 == 0`, which almost never fires (uneven batch sizes). Track the next threshold.
- Networks are never moved to GPU (`THETRAINING.py` picks a device and ignores it). Use one device everywhere, including `load()`.
- `PPO(env, **config)` silently creates attributes for unknown keys (Ray Tune's `n_epochs`/`batch_size` were never applied). Raise on unknown keys, or map them explicitly.
- KL early stop breaks only the minibatch loop; it should end the epoch loop too.
- Remove `retain_graph=True` (actor and critic share no parameters).
- Make `max_timesteps_per_episode` (11000) consistent with `TimeLimit(3000)`; set `state=` explicitly from `retro.data.list_states`.
- `hyperparameter_tuning.py`: each trial calls `learn()` 10 times, so the LR schedule restarts every call. Make a trial one `learn()` call.
- `tests/` with pytest: value target equals raw advantage + V, GAE (terminated vs truncated, and a case that distinguishes `ep_dones[t]` from `[t+1]`), `TheRewards` with a fake env (section pays once, re-crossing pays nothing, reset clears), `ActionDWrapper` mapping, observation shape.

### Phase 3: reproducible experiments
- One config file (env, reward, PPO hyperparameters, steps, seed); scripts read it instead of hard-coded constants.
- Seed numpy, torch and the env.
- Each run writes to `runs/<name>_<timestamp>/`: config copy, git commit hash, TensorBoard logs, checkpoints (replaces `SummaryWriter('logs/')`).
- Log explained variance, clip fraction, furthest x, and each reward component separately (exposed in `info` by `TheRewards`).

### Phase 4: evaluation
- One `evaluate.py`: stochastic episodes, deterministic episodes with random 0–30 no-op starts, and a random baseline; mean/median/std of furthest x, length, deaths, completion; JSON next to the checkpoint; optional mp4 of the deterministic episode.
- `SB3Training.py` uses the same config, reward and evaluation.

### Phase 5: experiments (owner runs them; give exact commands)
1. Baseline reward vs section reward, 3 seeds each, same steps. Plot furthest x mean ± spread; save a replay of each.
2. SB3 under the same setup.
3. One follow-up chosen from the result: if it still dies at the first enemy, rebalance death/per-step penalties or penalise losing the partner Kong (needs a RAM byte; search for it the way `ram_search_x.py` does); if it stalls later, add frame skip (4).

### Phase 6: presentation
- README as a research summary: question, setup (incl. `retro.import`, RAM addresses and how they were found), results figure, videos, limitations, and the reward-hacking findings (LEFT-penalty exploit, early-death break-even).
- Optional, suggest before doing: `src/`, `scripts/`, `configs/`, `tests/` layout.
- Advanced exploration (RND, Go-Explore, curriculum) only after Phase 5 shows where PPO plateaus.
