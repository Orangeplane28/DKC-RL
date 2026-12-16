import json
from pathlib import Path

import numpy as np
import pytest
import torch
from gymnasium import spaces

from myPPO import PPO


class FakeEnv:
    observation_space = spaces.Box(0, 255, (4, 84, 84, 1), np.uint8)
    action_space = spaces.Discrete(7)

    def __init__(self, ep_len=4, reward=1.0, truncate=False):
        self.ep_len, self.reward, self.truncate = ep_len, reward, truncate
        self.rng = np.random.default_rng(0)

    def _obs(self):
        self.last_obs = self.rng.integers(0, 256, (4, 84, 84, 1), dtype=np.uint8)
        return self.last_obs

    def reset(self):
        self.t = 0
        return self._obs(), {}

    def step(self, action):
        self.t += 1
        end = self.t == self.ep_len
        return self._obs(), self.reward, end and not self.truncate, end and self.truncate, {}


@pytest.fixture(autouse=True)
def in_tmp_dir(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # PPO writes logs/ and ckpts/ to the cwd
    torch.manual_seed(0)
    np.random.seed(0)


@pytest.mark.parametrize("bootstrap, expected", [
    (0.0, [2.075, 0.5]),  # terminated; masking with dones[t+1] would give 0.725 first
    (3.0, [3.29, 3.2]),   # truncated
])
def test_gae_and_value_targets(bootstrap, expected):
    agent = PPO(FakeEnv(), gamma=0.9, lam=0.5)
    values = [0.5, 1.5]
    adv, returns = agent.calculate_gae([[1.0, 2.0]], [values], [[False, True]], [bootstrap])
    assert adv.tolist() == pytest.approx(expected)
    assert returns.tolist() == pytest.approx([a + v for a, v in zip(expected, values)])


def test_gae_does_not_leak_across_episodes():
    agent = PPO(FakeEnv(), gamma=0.9, lam=0.5)
    adv, _ = agent.calculate_gae([[1.0], [100.0]], [[0.0], [0.0]], [[True], [True]], [0.0, 0.0])
    assert adv.tolist() == pytest.approx([1.0, 100.0])


@pytest.mark.parametrize("truncate", [False, True])
def test_rollout_bootstraps_only_truncated_episodes(truncate):
    env = FakeEnv(truncate=truncate)
    agent = PPO(env, timesteps_per_batch=4)
    bootstrap = agent.rollout()[-1]
    final_value = agent.critic(agent._process_observation(env.last_obs)).item()
    assert bootstrap == pytest.approx([final_value if truncate else 0.0])


def test_critic_trains_toward_raw_returns(monkeypatch):
    targets = []
    mse = torch.nn.MSELoss.forward

    def spy(self, pred, target):
        targets.extend(target.tolist())
        return mse(self, pred, target)

    monkeypatch.setattr(torch.nn.MSELoss, "forward", spy)
    # one-step episodes paying 100, so every return is exactly 100 whatever V says
    PPO(FakeEnv(ep_len=1, reward=100.0), timesteps_per_batch=8).learn(8)
    assert targets and targets == pytest.approx([100.0] * len(targets), abs=1e-3)


def test_checkpoints_when_a_batch_passes_the_interval():
    agent = PPO(FakeEnv(), timesteps_per_batch=8, checkpoint_every=10)
    agent.learn(40)
    steps = sorted(int(p.stem.split("_")[-1]) for p in Path("ckpts").glob("*.pth"))
    assert steps == [16, 24, 32, 40]


def test_everything_lives_on_one_device():
    agent = PPO(FakeEnv(), timesteps_per_batch=4)
    batch_obs, batch_acts, batch_log_probs = agent.rollout()[:3]
    assert batch_obs.shape == (4, 4, 84, 84)
    tensors = [batch_obs, batch_acts, batch_log_probs, *agent.actor.parameters(), *agent.critic.parameters()]
    assert {t.device.type for t in tensors} == {"cuda" if torch.cuda.is_available() else "cpu"}


def test_save_load_round_trip():
    agent = PPO(FakeEnv(), timesteps_per_batch=4)
    agent.learn(4)
    agent.save("a.pth")
    other = PPO(FakeEnv(), timesteps_per_batch=4)
    other.load("a.pth")
    for p, q in zip(agent.actor.parameters(), other.actor.parameters()):
        assert torch.equal(p, q)
    other.learn(4)


def test_unknown_hyperparameter_raises():
    with pytest.raises(TypeError, match="n_epochs"):
        PPO(FakeEnv(), n_epochs=4)


def test_saved_hyperparameters_are_all_known():
    config = json.loads((Path(__file__).parents[1] / "best_hyperparameters.json").read_text())
    assert PPO(FakeEnv(), **config).lr == config["lr"]


def count_minibatches(agent, steps):
    sizes = []
    evaluate = agent.evaluate

    def spy(obs, acts):
        sizes.append(len(acts))
        return evaluate(obs, acts)

    agent.evaluate = spy
    agent.learn(steps)
    return sizes


def test_kl_early_stop_ends_all_epochs():
    agent = PPO(FakeEnv(), timesteps_per_batch=8, lr=1e-2, target_kl=1e-4)
    # the first update moves the policy, the second minibatch trips the KL check
    assert len(count_minibatches(agent, 8)) == 2


def test_minibatches_are_even():
    agent = PPO(FakeEnv(ep_len=9), timesteps_per_batch=9, n_updates_per_iteration=1, target_kl=1e9)
    assert count_minibatches(agent, 9) == [3, 2, 2, 2]


def test_learn_calls_back_every_iteration():
    seen = []
    PPO(FakeEnv(), timesteps_per_batch=8).learn(24, callback=lambda a: seen.append(int(a.logger['timesteps'])))
    assert seen == [8, 16, 24]
