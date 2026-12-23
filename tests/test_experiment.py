import json

import pytest
import torch

import experiment
from experiment import load_config, make_run_dir, seed_all
from myPPO import PPO
from TheRewards import TheRewards
from test_env import FakeRetro
from test_ppo import FakeEnv, vec


def test_config_matches_the_code():
    cfg = load_config()
    assert TheRewards(FakeRetro(), **cfg["reward"]).section_reward == 6
    assert PPO(FakeEnv(), **cfg["ppo"]).lr == cfg["ppo"]["lr"]


def test_overrides():
    cfg = load_config(["name=baseline", "seed=2", "ppo.lr=3e-5", "reward.section_reward=0"])
    assert (cfg["name"], cfg["seed"], cfg["ppo"]["lr"], cfg["reward"]["section_reward"]) == ("baseline", 2, 3e-5, 0)
    assert load_config(["reward.idle_on_progress=false"])["reward"]["idle_on_progress"] is False
    assert load_config(["reward.idle_on_progress=true"])["reward"]["idle_on_progress"] is True
    with pytest.raises(KeyError):
        load_config(["ppo.learning_rate=1"])


def test_run_dir_records_config_and_commit(tmp_path, monkeypatch):
    monkeypatch.setattr(experiment.subprocess, "check_output", lambda *a, **kw: "abc123\n")
    monkeypatch.setattr(experiment, "ROOT", tmp_path)
    run_dir = make_run_dir({"name": "x", "seed": 3})
    assert run_dir.parent == tmp_path / "runs" and run_dir.name.startswith("x_")
    assert json.loads((run_dir / "config.json").read_text()) == {"name": "x", "seed": 3}
    assert (run_dir / "commit.txt").read_text() == "abc123\n"


def test_same_seed_same_weights(tmp_path):
    def train(seed):
        env = vec()
        seed_all(seed, env)
        agent = PPO(env, timesteps_per_batch=8)
        agent.learn(16, tmp_path / str(seed))
        return torch.cat([p.detach().flatten() for p in agent.actor.parameters()])

    first = train(1)
    assert torch.equal(first, train(1))
    assert not torch.equal(first, train(2))


def test_config_files_differ_only_where_they_say():
    base, sect, v3 = (load_config(config=experiment.ROOT / f"configs/{n}.json") for n in ("base", "sect", "v3"))
    assert (base["reward"]["section_reward"], sect["reward"]["section_reward"]) == (0, 6)
    assert {k: v for k, v in base.items() if k not in ("name", "reward")} == {k: v for k, v in sect.items() if k not in ("name", "reward")}
    changed = {k for k in sect["reward"] if sect["reward"][k] != v3["reward"][k]}
    assert changed == {"completion_bonus", "kong_loss_penalty", "idle_on_progress", "scale"}
    assert (v3["reward"]["completion_bonus"], v3["reward"]["kong_loss_penalty"], v3["reward"]["idle_on_progress"], v3["reward"]["scale"]) == (200, -50, True, 0.1)
    assert v3["ppo"] == load_config()["ppo"]


def test_overrides_apply_on_top_of_a_config_file():
    cfg = load_config(["name=v3_s2", "seed=2", "reward.scale=0.5"], experiment.ROOT / "configs/v3.json")
    assert (cfg["name"], cfg["seed"], cfg["reward"]["scale"], cfg["reward"]["completion_bonus"]) == ("v3_s2", 2, 0.5, 200)


def test_config_file_with_an_unknown_key_raises(tmp_path):
    (tmp_path / "bad.json").write_text('{"reward": {"sectoin_reward": 1}}')
    with pytest.raises(KeyError, match="sectoin_reward"):
        load_config(config=tmp_path / "bad.json")
