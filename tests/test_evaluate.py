import json
import shutil

import pytest

import experiment
import makeenviornment
from compare import find_pair
from evaluate import evaluate, periodic_eval, run_episode
from experiment import load_config
from myPPO import PPO
from SB3Training import train_sb3_ppo
from test_env import FakeRetro
from TheRewards import TheRewards

XS = [54, 54, 90, 130, 120]


@pytest.fixture
def fake_retro(tmp_path, monkeypatch):
    shutil.copy(experiment.ROOT / "config.json", tmp_path)
    monkeypatch.setattr(experiment, "ROOT", tmp_path)
    monkeypatch.setattr(experiment.subprocess, "check_output", lambda *a, **kw: "abc123\n")
    monkeypatch.setattr(makeenviornment.retro, "make", lambda **kw: FakeRetro(xs=XS, lives=[5] * 40 + [4]))
    return tmp_path


def test_noops_come_before_the_policy():
    env = TheRewards(FakeRetro(xs=XS, lives=[5] * 10 + [4]))
    ep = run_episode(env, lambda obs: 1, noops=3)
    assert ep["died"] and not ep["completed"]
    assert (ep["furthest_x"], ep["length"], ep["actions"]) == (130, 10, {"RIGHT": 7})


def test_leaving_the_level_completes_the_episode():
    env = TheRewards(FakeRetro(xs=[54, 2163, 2303, 5290, 0, 0, 9999], maps=[0] * 5 + [1]))
    ep = run_episode(env, lambda obs: 1, noops=0)
    assert ep["completed"] and not ep["died"]
    assert (ep["furthest_x"], ep["length"]) == (5290, 5)


def test_side_rooms_are_not_progress_or_completion():
    env = TheRewards(FakeRetro(xs=[54, 52, 0, 176, 176, 0, 54, 81], dk_xs=[54, 52, 0, 45328, 45241, 0, 54, 81],
                               lives=[5] * 8 + [4]))
    ep = run_episode(env, lambda obs: 1, noops=0)
    assert ep["died"] and not ep["completed"]
    assert (ep["furthest_x"], ep["length"]) == (81, 8)
    assert ep["return"] == pytest.approx(6 - 150 - 8 * 0.05)


def test_custom_and_sb3_get_the_same_protocol(fake_retro):
    cfg = load_config(["name=sb3", "total_steps=16", "ppo.timesteps_per_batch=8"])
    train_sb3_ppo(cfg)
    custom_dir = experiment.make_run_dir({**cfg, "name": "custom"})
    PPO(makeenviornment.make_dkc_env()).save(custom_dir / "final.pth")
    other_dir = experiment.make_run_dir({**cfg, "name": "other", "seed": 5})
    PPO(makeenviornment.make_dkc_env()).save(other_dir / "final.pth")

    pair = find_pair()
    assert pair[0] == custom_dir / "final.pth" and pair[1].suffix == ".zip"
    evaluate(pair, episodes=3)
    results = [json.loads((ckpt.parent / "final_eval.json").read_text()) for ckpt in pair]
    assert results[0]["random"] == results[1]["random"]
    for r in results:
        for mode in ("random", "stochastic", "deterministic"):
            assert [ep["noops"] for ep in r[mode]["episodes"]] == [0, 1, 2]
            assert (r[mode]["furthest_x"]["mean"], r[mode]["deaths"], r[mode]["completions"]) == (130, 3, 0)


def test_old_checkpoints_keep_their_action_count(fake_retro):
    old, new = fake_retro / "old.pth", fake_retro / "new.pth"
    PPO(makeenviornment.make_dkc_env(n_actions=7)).save(old)
    PPO(makeenviornment.make_dkc_env()).save(new)
    evaluate([old, new], episodes=2)
    results = [json.loads((fake_retro / f"{name}_eval.json").read_text()) for name in ("old", "new")]
    assert [r["env"]["n_actions"] for r in results] == [7, 8]
    assert results[0]["deterministic"]["action_mix"]["RIGHT+Y+B"] == 0


def test_periodic_eval_uses_the_run_config(fake_retro):
    run_dir = experiment.make_run_dir(load_config(["name=r", "env.max_episode_steps=2"]))
    scalars = periodic_eval(run_dir)(PPO(makeenviornment.make_dkc_env()))
    assert scalars["stochastic/furthest_x"] == scalars["greedy/furthest_x_max"] == 90  # 130 with the 6000-frame limit
    assert scalars["stochastic/completion_rate"] == scalars["greedy/completion_rate"] == 0


def test_each_checkpoint_gets_its_own_config(fake_retro):
    short = experiment.make_run_dir(load_config(["name=short", "env.max_episode_steps=2", "reward.section_reward=0"]))
    default = experiment.make_run_dir(load_config(["name=default"]))
    for run_dir in (short, default):
        PPO(makeenviornment.make_dkc_env()).save(run_dir / "final.pth")
    evaluate([short / "final.pth", default / "final.pth"], episodes=2)
    results = [json.loads((d / "final_eval.json").read_text()) for d in (short, default)]
    assert [r["env"]["max_episode_steps"] for r in results] == [2, 6000]
    assert [r["reward"]["section_reward"] for r in results] == [0, 6]
    assert [r["deterministic"]["furthest_x"]["mean"] for r in results] == [90, 130]
    assert [r["random"]["furthest_x"]["mean"] for r in results] == [90, 130]


def test_eval_and_training_noops_are_both_agent_steps(monkeypatch):
    fake = FakeRetro(xs=XS)
    monkeypatch.setattr(makeenviornment.retro, "make", lambda **kw: fake)
    env = makeenviornment.make_dkc_env(frame_skip=4, max_episode_steps=12)
    ep = run_episode(env, lambda obs: 1, noops=3)
    assert (fake.t, ep["length"], ep["actions"]) == (12, 3, {})  # 3 no-ops = 12 frames, the whole episode
    env = makeenviornment.make_dkc_env(frame_skip=4, noop_max=30)
    env.reset(seed=0)
    assert fake.t % 4 == 0 and 0 < fake.t <= 120
