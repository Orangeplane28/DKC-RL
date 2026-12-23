# DKC-RL

PPO on Donkey Kong Country (SNES), Jungle Hijinxs, via stable-retro + Gymnasium: does a RAM-based progress reward fix PPO's exploration failure, and what does the agent exploit under each reward?

## Clips

Short cuts from the Phase 5 evaluation episodes (`media/`, 2x speed except the first):
- [base_s2_collapse.mp4](media/base_s2_collapse.mp4): a baseline seed whose policy collapsed to holding B. After the automatic walk-in it stands still until the 3000-step limit and never dies.
- [sect_s2_stall.mp4](media/sect_s2_stall.mp4): the deterministic section-reward policy runs right, gets stuck at a ledge until a Kremling hits DK, then Diddy stalls at the next ledge (x 3714) because it never jumps there.
- [sect_s0_completion.mp4](media/sect_s0_completion.mp4): a sampled section-reward episode (no-op start 18, replayed from `routes/sect_s0_stoch_noop18.npy`) where Diddy gets past that staircase and reaches the exit.
- [sect_s1_full.mp4](media/sect_s1_full.mp4): a whole deterministic section-reward episode (sect_s1, no-op start 0), normal speed. It reaches the same ledge (x 3714), loses DK there, and Diddy holds RIGHT until the next Kremling ends the episode at step 1965.

## Setup

Python 3.11, Linux (developed on Ubuntu under WSL2).

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements-lock.txt   # exact versions behind the results; requirements.txt has the loose ones
python -m retro.import roms/           # once; put your own Donkey Kong Country (USA) ROM in roms/ first
pytest                                 # optional
```

The ROM is not included. `retro.import` copies it into stable-retro's data, where `DonkeyKongCountry-Snes-v0` finds it.

## Reproducing Phase 5

All settings are in `config.json`; every run writes its config, commit and checkpoints to `runs/<name>_<timestamp>/`.
The baseline (`base`) and the first section-reward runs (`sect`) were trained at commit 0602c50, when progress was read from DK's x; `sectv2` was trained with the fixed x. From the repo root:

```bash
git worktree add ../DKC-RL-phase5 0602c50
(cd ../DKC-RL-phase5 && python phase5.py --out "$OLDPWD")   # trains base_s0..2 and sect_s0..2 into ./runs
python phase5.py                                              # trains sectv2_s0..2, evaluates all nine, writes results/phase5b_*
git worktree remove ../DKC-RL-phase5
```

Each run is 1M env steps (about 1.5-2 h on an RTX 3070 Ti laptop GPU); both scripts skip finished runs, so they can be restarted after a crash. Evaluation is 31 episodes per policy with 0-30 no-op starts (`evaluate.py`). Retraining on a GPU may not be bit-identical to the original runs.
