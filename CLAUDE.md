# DKC-RL

PPO agent for Donkey Kong Country (SNES), Jungle Hijinxs Level 1, via stable-retro + Gymnasium.
Goal: a small controlled study of reward design and exploration in a sparse-reward platformer, presentable as a portfolio/research project. Not just "PPO plays DKC".
Research question: does a RAM-based progress reward fix PPO's exploration failure on Level 1, and what does the agent exploit under each reward?
Success metric: evaluation furthest x (and deaths, completion) across 3+ seeds, baseline vs intervention, with replays.
Owner knows undergrad CS, linear algebra, probability and intro RL. Priority is working code; keep explanations short.

**Status (2026-12-23):** Phase 5 is finished and presented (README, figures, videos). The training engine was then extended (vector envs, frame skip, no-op starts, 6000-frame limit, an 8th action, resume, periodic eval) for a new round of runs; results from before that are reproducible only at commit d31243b (see `README.md`). Exact package versions in `requirements-lock.txt`, MIT `LICENSE`.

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
- Compute: an RTX 3070 Ti (laptop) is visible to PyTorch in WSL and custom PPO uses it (`agent.device`). Full training iterations (rollout + update), frames/s: 1 env 151 (frame skip 1) / 364 (skip 4); 4 envs 416 / 969; 8 envs 535 / 1649. Peak RAM (PSS, main + workers) 2.1 GB with 1 env, 2.6 GB with 8 (~75 MB per extra worker; RSS sum 4.8 GB).

## Pipeline (confirmed in code)
`makeenviornment.make_dkc_env()`:
`retro.make("DonkeyKongCountry-Snes-v0")` (the `-v0` is required; `state=` is set explicitly to Level 1)
→ `ActionDWrapper` (Discrete `n_actions`=8: noop, RIGHT, LEFT, B=jump, RIGHT+B, Y=run/roll, RIGHT+Y, RIGHT+Y+B; `n_actions=7` is the old set)
→ `TheRewards` → `TimeLimit(max_episode_steps=6000)` → `FrameSkip(frame_skip)` → `PreprocessFrame` (gray 84×84×1) → `FrameStackObservation(4)` → `NoopReset(noop_max)`.
- `TheRewards` and `TimeLimit` sit below the frame skip, so rewards, `idle_threshold` and `max_episode_steps` count emulator frames (1/60 s). `FrameSkip` repeats the action, sums rewards and reward parts, stops on termination/truncation; the stack holds the last 4 agent steps.
- `NoopReset`: 0..`noop_max` no-op agent steps after each reset, drawn from the env's seeded `np_random`. Training only; evaluation forces `noop_max=0` and sets its own. Both count agent steps, so at `frame_skip=4` training's 0-30 and evaluate.py's 0-30 starts are both 0-120 frames.
- `config.json` defaults since 2026-12-23: `num_envs` 8, `frame_skip` 4, `noop_max` 30, gamma 0.99, lam 0.95, ent_coef 0.01, lr 2.5e-4, clip 0.2 (Phase 5 used the tuned gamma/lam/clip/ent_coef, 1 env, no skip).
- `make_vec_env(cfg)`: `ppo.num_envs` emulators, one per forked process (`AsyncVectorEnv`, same-step autoreset; workers ignore SIGINT so Ctrl+C saves `interrupted.pth` cleanly). The env factory also runs once in the main process to read the spaces.
- `myPPO.py`: separate actor/critic Nature-CNNs (`cnn.py`), GAE, clipped surrogate, entropy bonus, MSE value loss, grad clip 0.5, linear LR anneal, KL early stop (logs only trained minibatches). A rollout is `timesteps_per_batch` agent steps across all envs; unfinished episodes carry over and bootstrap from V at the batch edge; truncation bootstraps from V(final obs). Timesteps, `total_steps`, `checkpoint_every`, `eval_every` and the LR schedule count frames (agent steps × frame_skip).
- Checkpoints hold weights, optimisers, frame count, iteration and numpy/torch/CUDA RNG states. `THETRAINING.py --resume runs/<run>` continues from the newest `.pth` with the run's own config (emulator states aren't saved: envs restart their episodes).
- Periodic eval every `ppo.eval_every` frames (`evaluate.periodic_eval`, in the main process): 10 stochastic + 10 greedy episodes with 0, 3, ..., 27 no-op starts, logged under `Eval/` (furthest x mean and max, completion rate). ~90 s each at frame skip 1 with an untrained policy.
- `configs/{base,sect,v3}.json`: layers merged onto `config.json` (unknown keys raise), then command-line overrides: `THETRAINING.py --config configs/sect.json name=sect_s0 seed=0`. base = section_reward 0, sect = 6, v3 = sect + completion_bonus 200, kong_loss_penalty −50, idle_on_progress, scale 0.1. The run dir records the merged config.
- Entry points: `THETRAINING.py` (custom PPO, 10M), `diagnostic_run.py` (custom PPO, 200k), `SB3Training.py` (SB3 with the same config and overrides; ignores `num_envs` and counts agent steps, so it matches custom PPO only at `num_envs=1`, `frame_skip=1`), `hyperparameter_tuning.py` (Ray Tune + Optuna, writes `config_tuned.json` in `config.json` layout).
- Eval/analysis: `evaluate.py` (the eval protocol: random vs stochastic vs deterministic, any number of `.pth`/`.zip`; each checkpoint in its own run's `config.json` env and reward with its own action count), `compare.py` (`evaluate.py` on the newest SB3 run and the custom run with the same config and seed), `phase5.py` (Phase 5b: trains `sectv2_s0..2`, evaluates them with the existing `base_*` and `sect_*` runs, table and plot in `results/phase5b_*`; restartable), `validate.py` (RAM checks), `save.py`/`replay_saved.py` (recordings).
- Setup on a fresh machine: `pip install -r requirements-lock.txt` (exact versions; `requirements.txt` is the loose list), then once `python -m retro.import roms/`. Dev extras (tests, tuning, recording): `requirementstest.txt`.

## Reward (`TheRewards.py`)
- score (= bananas) delta × 10, wraparound guarded
- death (lives drop) −150, and the episode ends
- LEFT −0.5; time −0.05/frame; idle −0.05/frame after 180 frames without score (all per frame, summed over a frame skip)
- section progress: +6 the first time the Kongs reach each new 40-px stretch of level x (`$00C5`, see RAM), max one per frame
- completing the level (map flag `$0B8E` set, no life lost) ends the episode as a true terminal (`info["completed"]`), no bonus
- Reward v3, all off by default (old configs unchanged): `completion_bonus` once on completion; `kong_loss_penalty` once when the lead Kong is lost without a life lost (`$056F` changes, `info["kong_lost"]`); `idle_on_progress` resets the idle counter on a new furthest x instead of on score; `scale` multiplies every part and the total. Parts `kong_loss` and `completion` are always in `reward_parts`.
- Native retro reward is not added (it was double-counted before).
- Known flaw: when not progressing, per-step penalties (~−0.1) make dying before ~1,500 steps cheaper than surviving. Not yet fixed.
- Known gap: the first hit only loses the partner Kong, which `lives` doesn't register, so it's free. Until 2026-12-19 (and in every training run so far) x was DK's `$0B1B`, which then froze: Diddy's progress paid nothing and her completions weren't detected. Fixed by switching to `$00C5` and the map flag.

## RAM addresses (found with ram_search_x.py, checked with validate.py)
- `$7E:00C5` 16-bit little-endian: Diddy's level x, the progress x in `TheRewards`. While DK leads she follows ~14 px behind (max 21; jitters up to ±17 px/frame while DK runs); once DK is lost she leads and it keeps tracking her to the exit, where it stops at ~5281-5293. Found with `ram_search_x.py routes/sect_s0_stoch_noop29.npy 1700` (Diddy alone), validated with `validate.py routes/*.npy`. Untested: what it reads after DK rejoins from a DK barrel.
- `$7E:0B1B` 16-bit: DK's level x (copy `$0FC3`). Freezes once DK is hit; reaches 5420 at the exit; 0 then 104 on the map. Now only used to detect side rooms.
- `$7E:056F` 8-bit: lead Kong, 1 = DK, 2 = Diddy. Found by replaying the hit routes frame by frame (bits constant before the hit, flipped after, never on `dk_exit`); flips on the frame DK is knocked away (sect_s2_det_noop0 1651, sect_s0_stoch_noop18 1631, noop29 1113, checked on screenshots), stays 1 on `dk_exit` and on `banana_hoard_death` (a life lost with both Kongs), and in `validate.py`'s scripted route goes 1→2 at 1412 without a life lost. It keeps 2 after a lost life and on the map/next level. Untested: DK rejoining from a DK barrel.
- The action set has no SELECT, so DK always leads, and since only the lead Kong takes hits, the first hit always loses DK.
- `$7E:0B8E` 8-bit (copy `$0BC2`): 1 on the map screen, else 0. Set on the exit frame (DK route `routes/dk_exit.npy`, both Phase 5 Diddy completions), and also ~270 frames after a lost life, because the game returns to the map after a death. `TheRewards` ends the episode on the life-loss step, so it never sees that case.
- `$7E:00A4` 8-bit: coarse scroll/tile counter, ~64 px per step. `$01F2`: facing flag. `$28xx`/`$40xx` mirror `$00xx`/`$18xx`. `$0B1D`, `$00AE`, `$00B2` also track Diddy alone but jump by 300-2300 px.
- Side rooms: DK's x reads ~45,300 in Kong's Banana Hoard (walk LEFT from the start) and ~27,900 in a room a training run found; Diddy's `$00C5` reads only 176-440 in the Banana Hoard. `TheRewards` holds the last x while DK's x > 10000. Limitations: a room where DK's x stays below 10,000, or a room entered by Diddy after DK is lost, isn't caught; its x then counts as level x, but only matters above the best x so far. Completion no longer depends on x.
- Old note, not reproduced: the level exit was recorded at x 4,430-4,900; the routes here exit at DK x 5420.
- Routes in `routes/` are discrete action lists (`ActionDWrapper` indices) replayed from reset; the emulator is deterministic, so they reproduce exactly.
- Read via `self.env.unwrapped.get_ram()`; combine as `low + 256 * high`.

## State as of 2026-12-19
Done (origin/main is at 0602c50, 2026-12-17; later commits are local only):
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

- Phase 5 (`phase5.py`, commit 0602c50): baseline (`section_reward=0`) vs section reward, seeds 0-2, 1M env steps each, everything else as in `config.json`. Eval: 31 episodes per policy (`evaluate.py` protocol). Table `results/phase5_table.md`, plot `results/phase5_furthest_x.png`, videos `runs/<run>/final.mp4`. "Deaths" counts lives lost only; losing DK to Diddy isn't one.

| run | policy | mean x | median | std | deaths | hit 3000-step limit | top actions |
|---|---|---|---|---|---|---|---|
| random | | 1181 | 1160 | 429 | 27 | 4 | uniform |
| base_s0 | stochastic | 2015 | 1511 | 1107 | 27 | 4 | RIGHT 32%, RIGHT+Y 22% |
| base_s1 | stochastic | 1521 | 1265 | 703 | 22 | 10 | B 32% |
| base_s2 | stochastic | 156 | 156 | 0 | 0 | 31 | B 100% |
| sect_s0 | stochastic | 2602 | 2549 | 1178 | 27 | 4 | RIGHT+Y 60% |
| sect_s1 | stochastic | 2278 | 2032 | 1038 | 29 | 2 | RIGHT+Y 47% |
| sect_s2 | stochastic | 2625 | 3044 | 1177 | 28 | 3 | RIGHT+Y 43% |
| base_s0 | deterministic | 378 | 290 | 308 | 3 | 28 | noop 95% |
| base_s1 | deterministic | 903 | 939 | 140 | 0 | 31 | noop 62% |
| base_s2 | deterministic | 156 | 156 | 0 | 0 | 31 | B 100% |
| sect_s0 | deterministic | 891 | 891 | 0 | 31 | 0 | RIGHT+Y 70% |
| sect_s1 | deterministic | 3756 | 3887 | 407 | 29 | 2 | RIGHT+Y 47% |
| sect_s2 | deterministic | 3943 | 3943 | 0 | 0 | 31 | RIGHT+Y 65% |

Pooled over seeds (93 episodes): stochastic baseline 1231 ± 963 (std of seed means) vs section 2502 ± 194; deterministic 479 ± 384 vs 2863 ± 1711. No completions recorded (but see below).
- Section reward beats baseline on every seed, stochastic and deterministic, and all three section seeds beat random when sampled. Baseline beats random on s0 and s1 (stochastic) only.
- The baseline's 0-death rows are timeouts, not skill: its deterministic policies stand still (noop 62-95%) until the 3000-step limit, so the early-death break-even doesn't drive them here.
- base_s2 collapsed to a single action: B on every step, stochastic too (entropy gone). x 54→156 is the automatic walk-in at level start (it happens whatever the action); DK then stands there for 3000 steps (return −279), never dies.
- sect_s2 deterministic (3943, 0 deaths, all 31 hit the limit): it runs right with both Kongs, stalls at 3551-3563 for ~250 steps, then DK is hit at x 3943 between steps 1700 and 1800. Diddy carries on alone but never moves past 3714 (`$00C5` and `$00A4` stop because she does), and she stays there until the time limit. Its 3943 is where DK flew when hit, about 230 px ahead of Diddy, so this row slightly overstates progress (corrected in v2 below). The "0 deaths" means it lost DK, not that it played cleanly.
- sect_s0 stochastic, two episodes at x 5892 (no-op starts 18 and 29, replayed exactly): not a side room. DK is hit at x 3948 / 3038, `$0B1B` freezes for ~500-1000 steps while Diddy plays on, then x drops to 104 on the map screen ("Jungle Hijinxs", lives still 5). Diddy finished the level. The drop (3038/3948 → 104) is under 4000, so `TheRewards` didn't count it as completed. Then the agent walked into the next level on the map (dark, rainy, almost certainly Ropey Rampage), where x reads 0 → 5892, and that became furthest x. So sect_s0 stochastic really has **2 completions**, and its 5892s are not valid x values.
- Implications for this table: in any episode where DK is lost, furthest x is DK's x at the hit (plus his flight), not the Kongs' real progress; completions by Diddy alone go unrecorded, and the episode then carries on into the next level. Training used the same DK-only x, so the section reward paid nothing for Diddy's progress. That may be why the stalls come right after DK is lost (hypothesis).
- Eval JSON returns use the current `config.json` reward (section 6) for baseline checkpoints too; only x, length, deaths and completions are comparable.

Phase 5 v2: the same six checkpoints and protocol, re-evaluated with the fixed measurement (`$00C5` x, completion from the map flag). `python phase5.py --prefix phase5_v2` → `results/phase5_v2_{table.md,summary.json,furthest_x.png}`; the v1 files are kept. The old per-run eval JSON and videos are in `runs/<run>/final_eval_v1.json` and `final_v1.mp4`. **Training is unchanged: every Phase 5 run was trained with the DK-only x (`$0B1B`) for the section reward and the old x-drop completion check.** Only the measurement changed.

| run | policy | mean x | median | std | deaths | completions |
|---|---|---|---|---|---|---|
| random | | 1440 | 1420 | 519 | 27/31 | 0/31 |
| base_s0 | stochastic | 2171 | 1741 | 1281 | 27/31 | 0/31 |
| base_s1 | stochastic | 1681 | 1793 | 628 | 22/31 | 0/31 |
| base_s2 | stochastic | 141 | 141 | 0 | 0/31 | 0/31 |
| sect_s0 | stochastic | 3274 | 3552 | 1393 | 25/31 | 4/31 |
| sect_s1 | stochastic | 2247 | 1871 | 1158 | 29/31 | 1/31 |
| sect_s2 | stochastic | 2991 | 3552 | 1402 | 29/31 | 1/31 |
| base_s0 | deterministic | 363 | 275 | 308 | 3/31 | 0/31 |
| base_s1 | deterministic | 891 | 927 | 140 | 0/31 | 0/31 |
| base_s2 | deterministic | 141 | 141 | 0 | 0/31 | 0/31 |
| sect_s0 | deterministic | 876 | 876 | 0 | 31/31 | 0/31 |
| sect_s1 | deterministic | 3629 | 3714 | 315 | 29/31 | 0/31 |
| sect_s2 | deterministic | 3717 | 3717 | 0 | 0/31 | 0/31 |

Pooled (93 episodes, ± std of seed means): stochastic baseline 1331 ± 1059 vs section 2837 ± 531, completions 0 vs 6; deterministic 465 ± 385 vs 2741 ± 1615, completions 0 vs 0.
- Same ranking as v1: section reward beats baseline on every seed and both policies, and now also completes the level. Six sampled episodes did (sect_s0 4, s1 1, s2 1); v1 recorded none. The level ends at x ≈ 5280-5300 on `$00C5`.
- When DK stays alive, x is ~14 px lower than in v1 (Diddy trails him), e.g. base_s2 156 → 141 and sect_s0 deterministic 891 → 876.
- When DK is lost, x now follows Diddy. Random rose from 1181 to 1440 because random episodes often lose DK and carry on. sect_s1 deterministic fell from 3756 to 3629 and sect_s2 from 3943 to 3717, because v1 counted where DK flew when hit.
- Both of those deterministic section policies end at x 3714-3717, at the same obstacle: a staircase of ledges that needs a jump (replayed, no-op start 0). DK first gets stuck against the ledge at DK x 3551 for ~200-250 steps, pressing RIGHT, until a Kremling walks down and hits him there; the 3887/3943 he reaches is his flight after the hit. Diddy goes on to the next ledge at 3714 and is stuck again: neither policy presses a jump action (B, RIGHT+B) there. sect_s1 holds RIGHT until the next Kremling kills Diddy; in sect_s2 that Kremling passes and it holds RIGHT+Y for the last ~1,200 steps.

Open problems:
- Phase 5b (`python phase5.py`) has run: `sectv2_s0..2` (section reward with the fixed x), results in `results/phase5b_*` (not yet committed or analysed). Pooled, sectv2 is below sect and above baseline: stochastic 2181 ± 63 (3/93 completions) vs sect 2837 ± 531 (6/93) vs baseline 1331 ± 1059 (0/93); deterministic 1856 ± 1510 vs 2741 ± 1615 vs 465 ± 385, and sectv2 dies in all 93 deterministic episodes.
- The baselines are not retrained. With `section_reward=0`, x reaches only logging, and the first 12 iterations of base_s0 reproduce exactly under the new code (all losses, returns and reward parts). The completion check also ends training episodes: no baseline training episode ended by a detected completion, but one by Diddy alone would have gone unnoticed, so that can't be fully excluded (0 of 186 baseline eval episodes complete the level).
- Find what `$00C5` reads after DK rejoins from a DK barrel (not seen yet).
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
