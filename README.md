# DKC-RL

This is a PPO agent, written from scratch in PyTorch, learning to play Jungle Hijinxs, the first level of Donkey Kong Country on the SNES. It plays from the screen alone. On a good run it reaches the exit, and on a bad one it spends fifty seconds staring at three bananas. Most of the project is about what separates the two: how you tell an agent that it is getting somewhere.

<p align="center">
  <img src="media/level_complete.gif" width="420" alt="DK is hit by a Kremling and Diddy carries on alone to the level exit">
</p>
<p align="center"><em>DK gets knocked out on the staircase and Diddy finishes the level alone (2x speed). My code scored this run as a failure, which turned out to be the most useful bug in the project.</em></p>

## How it plays

The agent sees the last four frames, shrunk to 84×84 and turned gray, so it can tell which way things are moving. Sixty times a second it picks one of seven inputs: nothing, left, right, jump, run/roll, or right combined with jump or run. One network chooses the action and a second one estimates how much reward is still to come. PPO improves both from recent play while keeping each update small.

Bananas are worth 10 points each. Losing a life costs 150 and ends the episode, and there are small penalties for pressing left, for taking time and for going too long without a banana. Nothing in that list says that the exit is to the right, so the experiment adds one thing: 6 points the first time the Kongs reach each new 40-pixel stretch of the level. The position comes from the console's memory and is used only for reward and scoring. The agent never sees it.

## What happened

I trained the agent with and without the progress reward, using three seeds of one million frames each and changing nothing else. Each trained agent then played 31 episodes in two ways: sampling its actions, as it does in training, and always taking its favourite one. The score is the furthest point reached. The exit is at about 5,290, and pressing random buttons gets to 1,440 on average.

Without the progress reward, the sampled agents averaged 1,331 and never finished the level. One seed decided that the answer to everything was the jump button and held it down for the whole episode, standing in front of three bananas. With the progress reward the average rose to 2,837, better than the baseline on every seed, and 6 of 93 episodes reached the exit.

<p align="center">
  <img src="media/baseline_standstill.gif" width="48%" alt="DK standing still in front of three bananas">
  <img src="media/ledge_stall.gif" width="48%" alt="DK and then Diddy stuck against a ledge">
</p>
<p align="center"><em>Left: a baseline agent holding jump forever. Right: a progress-reward agent running into a ledge until a Kremling settles the matter, after which Diddy gets stuck on the next one. Both at 2x speed.</em></p>

Always taking the favourite action never finished the level. Two of the three progress-reward agents got to about 3,700 this way and stopped at the same staircase, where they hold right against a ledge that needs a jump. Sampling adds enough randomness to sometimes get over it. The [full episode](media/sect_s1_full.mp4) shows one of them from the start.

![Furthest point reached in every evaluation episode, by reward and seed](results/phase5b_furthest_x.png)

*Every evaluation episode, one column per seed. Orange is the progress reward described so far, and green is the corrected version explained below. The numbers behind the plot are in [phase5b_table.md](results/phase5b_table.md).*

## Problems and solutions

**The progress meter was attached to the wrong monkey.** I found DK's position by searching the console's memory for a number that rises when he walks right. It worked until DK got hit, when Diddy takes over and DK's number freezes. Diddy's progress earned nothing, and finishing the level as Diddy didn't count. Replaying two odd episodes showed the agent completing the level, walking across the map and starting the next one while the score still said it had failed. I now read a different address that follows whichever Kong is left, and use the map screen to detect the exit. Scoring the same agents again turned zero completions into six.

I expected retraining with the corrected reward to help too. It didn't: those agents averaged 2,181 with 3 completions in 93 episodes. The seeds vary too much to say it is worse, but there is no sign that it is better.

**Going home looked like a speedrun.** Walking left at the start leads into Kong's Banana Hoard, where DK's position reads about 45,300 in a level that ends near 5,300. The reward now ignores positions that high and holds the last real one until the Kongs come back out.

**The critic was learning the wrong numbers.** PPO usually rescales its advantages, meaning how much better an action was than expected, before updating the policy. My code also used the rescaled values to build the critic's targets, so the critic never saw rewards at their real size. The targets now use the raw values and a test covers it. In two short runs after the fix, the critic ended up explaining about 60 to 70% of the variation in returns.

**31 episodes were really one episode.** The emulator is deterministic, so an agent that always takes its favourite action plays exactly the same game every time. Each evaluation episode now waits between 0 and 30 frames before handing over control, which gives 31 different starts.

## Optimizations

The networks originally ran on the CPU even when a GPU was available. Moving them over raised training from about 125 to 160 steps per second in a short benchmark, a modest gain because the single emulator is the real bottleneck. A million frames takes 1.5 to 2 hours on a laptop RTX 3070 Ti.

GPU memory was the other problem. Every batch has a different length, and PyTorch's cache grew to about 5.5 GB over a run. Frames are now stored as bytes and converted to floats one minibatch at a time, a quarter of the size, and the cache is cleared after each update. I didn't record the new peak. The obvious next steps are running several emulators at once and repeating each action for a few frames. Neither is implemented.

## Limitations

Three seeds is a small sample, and the baseline average is pulled down by the seed that stood still. Everything is trained and tested on one level from one starting point, so this says nothing about playing the rest of the game. The first hit only costs a Kong, not a life, so the agent isn't penalised for it. It also plans on a short horizon: with the discount I used, rewards more than about a second away fade quickly, which may be part of why it never learns to deal with the ledge. I haven't tested that.

## Running it

You need Linux or WSL, Python 3.11 and your own legally obtained copy of the USA ROM, placed in `roms/`.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements-lock.txt
python -m retro.import roms/
```

Settings live in `config.json`, and any of them can be overridden on the command line. These commands train one agent with the progress reward and one without, then evaluate both and save a video of each:

```bash
python THETRAINING.py name=progress_s0 seed=0 total_steps=1000000
python THETRAINING.py name=baseline_s0 seed=0 total_steps=1000000 reward.section_reward=0
python evaluate.py runs/*/final.pth --video
```

All settings are in `config.json`; every run writes its config, commit and checkpoints to `runs/<name>_<timestamp>/`.
The baseline (`base`) and the first section-reward runs (`sect`) were trained at commit 0602c50, when progress was read from DK's x; `sectv2` was trained with the fixed x at d31243b. After d31243b the training engine changed (parallel envs, frame skip, no-op starts, a 6000-frame limit, an 8th action, rollouts that no longer finish every episode), so Phase 5 can only be reproduced from worktrees at those two commits. From the repo root:

```bash
git worktree add ../DKC-RL-phase5 0602c50
git worktree add ../DKC-RL-phase5b d31243b
(cd ../DKC-RL-phase5 && python phase5.py --out "$OLDPWD")    # trains base_s0..2 and sect_s0..2 into ./runs
(cd ../DKC-RL-phase5b && python phase5.py --out "$OLDPWD")   # trains sectv2_s0..2, evaluates all nine, writes results/phase5b_*
git worktree remove ../DKC-RL-phase5
git worktree remove ../DKC-RL-phase5b
```

The current `evaluate.py` re-evaluates any of these checkpoints in its own run's settings (its `config.json`, 3000-frame limit, 7 actions).

Each run is 1M env steps (about 1.5-2 h on an RTX 3070 Ti laptop GPU); both scripts skip finished runs, so they can be restarted after a crash. Evaluation is 31 episodes per policy with 0-30 no-op starts (`evaluate.py`). Retraining on a GPU may not be bit-identical to the original runs.
