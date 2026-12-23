# DKC-RL

PPO on Donkey Kong Country (SNES), Jungle Hijinxs, via stable-retro + Gymnasium: does a RAM-based progress reward fix PPO's exploration failure, and what does the agent exploit under each reward?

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
