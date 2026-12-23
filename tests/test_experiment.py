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
