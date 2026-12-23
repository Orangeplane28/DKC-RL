from pathlib import Path

import numpy as np
import gymnasium as gym
import pytest
import torch
from gymnasium import spaces
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from myPPO import PPO


class FakeEnv(gym.Env):
    observation_space = spaces.Box(0, 255, (4, 84, 84, 1), np.uint8)
    action_space = spaces.Discrete(7)

    def __init__(self, ep_len=4, reward=1.0, truncate=False):
        self.ep_len, self.reward, self.truncate = ep_len, reward, truncate
        self.rng = np.random.default_rng(0)

    def _obs(self):
        self.last_obs = self.rng.integers(0, 256, (4, 84, 84, 1), dtype=np.uint8)
        return self.last_obs

    def reset(self, seed=None, options=None):
        self.t = 0
        return self._obs(), {}

    def step(self, action):
        self.t += 1
        end = self.t == self.ep_len
        info = {"best_x": 50 + self.t, "reward_parts": {"score": self.reward, "time": 0.0}}
        return self._obs(), self.reward, end and not self.truncate, end and self.truncate, info


def vec(n=1, **kw):
    return gym.vector.SyncVectorEnv([lambda: FakeEnv(**kw)] * n, autoreset_mode=gym.vector.AutoresetMode.SAME_STEP)


@pytest.fixture(autouse=True)
def in_tmp_dir(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # runs are written relative to the cwd
    torch.manual_seed(0)
    np.random.seed(0)


def column(*xs, dtype=torch.float):
    return torch.tensor(xs, dtype=dtype).reshape(len(xs), -1)


@pytest.mark.parametrize("truncated, final, expected", [
    (False, 0.0, [2.075, 0.5]),  # terminated; masking with dones[t+1] would give 0.725 first
    (True, 3.0, [3.29, 3.2]),    # truncated
])
def test_gae_and_value_targets(truncated, final, expected):
    agent = PPO(FakeEnv(), gamma=0.9, lam=0.5)
    values = column(0.5, 1.5)
    adv, returns = agent.calculate_gae(column(1.0, 2.0), values, column(False, not truncated, dtype=torch.bool),
                                       column(False, truncated, dtype=torch.bool), column(0.0, final), torch.tensor([99.0]))
    assert adv.tolist() == pytest.approx(expected)
    assert returns.tolist() == pytest.approx([a + v for a, v in zip(expected, [0.5, 1.5])])


def test_gae_does_not_leak_across_episodes():
    agent = PPO(FakeEnv(), gamma=0.9, lam=0.5)
    zeros, done = column(0.0, 0.0), column(True, True, dtype=torch.bool)
    adv, _ = agent.calculate_gae(column(1.0, 100.0), zeros, done, ~done, zeros, torch.tensor([99.0]))
    assert adv.tolist() == pytest.approx([1.0, 100.0])


def test_gae_per_env_with_batch_edge_bootstrap():
    # env 0 runs on past the batch edge, env 1 is truncated at t=0 and starts a new episode at t=1
    agent = PPO(FakeEnv(), gamma=0.9, lam=0.5)
    rews, vals = torch.tensor([[1.0, 1.0], [2.0, 2.0]]), torch.tensor([[0.5, 0.5], [1.5, 1.5]])
    truncs = torch.tensor([[False, True], [False, False]])
    final_vals = torch.tensor([[0.0, 3.0], [0.0, 0.0]])
    adv, _ = agent.calculate_gae(rews, vals, torch.zeros_like(truncs), truncs, final_vals, torch.tensor([10.0, 10.0]))
    edge = 2 + 0.9 * 10 - 1.5
    assert adv.tolist() == pytest.approx([1 + 0.9 * 1.5 - 0.5 + 0.45 * edge, 1 + 0.9 * 3 - 0.5, edge, edge])


def old_gae(gamma, lam, rewards, values, dones, bootstrap_vals):
    # calculate_gae before num_envs, on whole episodes
    out = []
    for ep_rews, ep_vals, ep_dones, boot in zip(rewards, values, dones, bootstrap_vals):
        adv, last = [], 0
        for t in reversed(range(len(ep_rews))):
            nxt = ep_vals[t + 1] * (1 - ep_dones[t]) if t + 1 < len(ep_rews) else boot
            last = ep_rews[t] + gamma * nxt - ep_vals[t] + gamma * lam * (1 - ep_dones[t]) * last
            adv.insert(0, last)
        out += adv
    return out


@pytest.mark.parametrize("truncate", [False, True])
def test_one_env_reproduces_the_old_gae(truncate):
    env = vec(ep_len=4, reward=1.0, truncate=truncate)
    agent = PPO(env, timesteps_per_batch=8, gamma=0.9, lam=0.5)
    _, _, _, rews, vals, terms, truncs, final_vals, last_vals = agent.rollout()
    rews, vals, final_vals = rews.flatten().tolist(), vals.flatten().tolist(), final_vals.flatten().tolist()
    dones = [t or u for t, u in zip(terms.flatten().tolist(), truncs.flatten().tolist())]
    assert sum(dones) == 2 and dones[3] and dones[7]
    expected = old_gae(0.9, 0.5, [rews[:4], rews[4:]], [vals[:4], vals[4:]], [dones[:4], dones[4:]],
                       [final_vals[3], final_vals[7]] if truncate else [0.0, 0.0])
    adv, _ = agent.calculate_gae(column(*rews), column(*vals), terms.cpu(), truncs.cpu(), column(*final_vals), last_vals.cpu())
    assert adv.tolist() == pytest.approx(expected, abs=1e-5)


@pytest.mark.parametrize("truncate", [False, True])
def test_rollout_bootstraps_only_truncated_episodes(truncate):
    agent = PPO(vec(truncate=truncate), timesteps_per_batch=4)
    final_vals = agent.rollout()[7]
    rng = np.random.default_rng(0)  # the fake env's obs stream: the reset obs, then one per step
    final_obs = [rng.integers(0, 256, (4, 84, 84, 1), dtype=np.uint8) for _ in range(5)][-1]
    expected = agent.critic(agent._process_observation(final_obs)).item() if truncate else 0.0
    assert final_vals.flatten().tolist() == pytest.approx([0, 0, 0, expected])


def test_unfinished_episodes_carry_over():
    agent = PPO(vec(ep_len=6, reward=2.0), timesteps_per_batch=4)
    agent.rollout()
    assert agent.logger['batch_lens'] == []
    _, _, _, _, _, terms, *_ = agent.rollout()
    assert terms.flatten().tolist() == [False, True, False, False]
    assert (agent.logger['batch_lens'], agent.logger['batch_rets'], agent.logger['reward_parts']["score"]) == ([6], [12.0], 12.0)


def test_rollout_splits_the_batch_across_envs():
    agent = PPO(vec(3, ep_len=2), timesteps_per_batch=12)
    batch_obs, batch_acts, *_ = agent.rollout()
    assert batch_obs.shape == (4, 3, 4, 84, 84) and batch_acts.shape == (4, 3)
    assert agent.logger['batch_lens'] == [2] * 6 and agent.logger['batch_best_x'] == [52] * 6


def test_critic_trains_toward_raw_returns(monkeypatch):
    targets = []
    mse = torch.nn.MSELoss.forward

    def spy(self, pred, target):
        targets.extend(target.tolist())
        return mse(self, pred, target)

    monkeypatch.setattr(torch.nn.MSELoss, "forward", spy)
    # one-step episodes paying 100, so every return is exactly 100 whatever V says
    PPO(vec(ep_len=1, reward=100.0), timesteps_per_batch=8).learn(8, "run")
    assert targets and targets == pytest.approx([100.0] * len(targets), abs=1e-3)


def test_checkpoints_when_a_batch_passes_the_interval():
    agent = PPO(vec(), timesteps_per_batch=8, checkpoint_every=10)
    agent.learn(40, "run")
    steps = sorted(int(p.stem.split("_")[-1]) for p in Path("run").glob("ckpt_*.pth"))
    assert steps == [16, 24, 32, 40]


def test_everything_lives_on_one_device():
    agent = PPO(vec(), timesteps_per_batch=4)
    batch_obs, batch_acts, batch_log_probs = agent.rollout()[:3]
    assert batch_obs.shape == (4, 1, 4, 84, 84)
    assert batch_obs.dtype == torch.uint8
    tensors = [batch_obs, batch_acts, batch_log_probs, *agent.actor.parameters(), *agent.critic.parameters()]
    assert {t.device.type for t in tensors} == {"cuda" if torch.cuda.is_available() else "cpu"}


def test_save_load_round_trip():
    agent = PPO(vec(), timesteps_per_batch=4)
    agent.learn(4, "run")
    agent.save("a.pth")
    other = PPO(vec(), timesteps_per_batch=4)
    other.load("a.pth")
    for p, q in zip(agent.actor.parameters(), other.actor.parameters()):
        assert torch.equal(p, q)
    other.learn(4, "run")


def test_resume_continues_steps_schedule_and_rng():
    def stop(agent):
        raise KeyboardInterrupt

    agent = PPO(vec(), timesteps_per_batch=8, checkpoint_every=16)
    with pytest.raises(KeyboardInterrupt):
        agent.learn(32, "run", callback=stop)
    agent.save("interrupted.pth")
    expected = np.random.rand(), torch.rand(1).item()
    np.random.seed(5), torch.manual_seed(5)

    seen = []
    resumed = PPO(vec(), timesteps_per_batch=8, checkpoint_every=16)
    resumed.load("interrupted.pth", resume=True)
    assert (np.random.rand(), torch.rand(1).item()) == expected
    resumed.learn(32, "run", callback=lambda a: seen.append(a.logger['timesteps']))
    assert seen == [16, 24, 32]
    assert sorted(p.name for p in Path("run").glob("ckpt_*.pth")) == ["ckpt_16.pth", "ckpt_32.pth"]
    lrs = logged("Train/learning_rate")
    assert lrs[0] == pytest.approx(2.5e-4 * (1 - 7 / 32)) and lrs[-1] == pytest.approx(2.5e-4 * (1 - 31 / 32))


def test_unknown_hyperparameter_raises():
    with pytest.raises(TypeError, match="n_epochs"):
        PPO(FakeEnv(), n_epochs=4)


def count_minibatches(agent, steps):
    sizes = []
    evaluate = agent.evaluate

    def spy(obs, acts):
        sizes.append(len(acts))
        return evaluate(obs, acts)

    agent.evaluate = spy
    agent.learn(steps, "run")
    return sizes


def test_kl_early_stop_ends_all_epochs():
    agent = PPO(vec(), timesteps_per_batch=8, lr=1e-2, target_kl=1e-4)
    # the first update moves the policy, the second minibatch trips the KL check
    assert len(count_minibatches(agent, 8)) == 2


def test_kl_early_stop_logs_only_trained_minibatches():
    agent = PPO(vec(), timesteps_per_batch=8, lr=1e-2, target_kl=1e-4)
    agent.learn(8, "run")
    # one minibatch trained (policy unchanged, so ratio 1); the rejected second one must not leak into the logs
    assert logged("Loss/clip_fraction") == [0] and logged("Loss/approx_kl")[0] <= 1e-4
    assert all(len(logged(f"Loss/{k}")) == 1 for k in ("actor_loss", "critic_loss", "entropy"))
    assert len(logged("Train/learning_rate")) == 1


def test_minibatches_are_even():
    agent = PPO(vec(ep_len=9), timesteps_per_batch=9, n_updates_per_iteration=1, target_kl=1e9)
    assert count_minibatches(agent, 9) == [3, 2, 2, 2]


def test_learn_calls_back_every_iteration():
    seen = []
    PPO(vec(), timesteps_per_batch=8).learn(24, "run", callback=lambda a: seen.append(int(a.logger['timesteps'])))
    assert seen == [8, 16, 24]


def test_periodic_eval_is_logged():
    calls = []

    def evaluate(agent):
        calls.append(agent.logger['timesteps'])
        return {"greedy/furthest_x": 100.0 + len(calls), "greedy/completion_rate": 0.5}

    PPO(vec(), timesteps_per_batch=8, eval_every=16).learn(40, "run", evaluate=evaluate)
    assert calls == [16, 32]
    assert logged("Eval/greedy/furthest_x") == [101, 102] and logged("Eval/greedy/completion_rate") == [0.5, 0.5]


def test_timesteps_count_frames():
    seen = []
    PPO(vec(), 4, timesteps_per_batch=8).learn(64, "run", callback=lambda a: seen.append(int(a.logger['timesteps'])))
    assert seen == [32, 64]


def logged(tag):
    events = EventAccumulator("run").Reload()
    return [e.value for e in events.Scalars(tag)]


def test_logs_progress_and_reward_parts():
    PPO(vec(reward=2.0), timesteps_per_batch=8).learn(16, "run")
    assert logged("Train/furthest_x_max") == logged("Train/furthest_x_mean") == [54, 54]
    assert logged("Reward/score") == logged("Train/avg_episode_reward") == [8, 8]
    assert logged("Reward/time") == [0, 0]


def test_logs_explained_variance():
    agent = PPO(vec(), timesteps_per_batch=4)
    adv, returns = torch.tensor([1.0, -1, 1, -1]), torch.tensor([3.0, -3, 3, -3])
    agent.calculate_gae = lambda *a: (adv.to(agent.device), returns.to(agent.device))
    agent.learn(4, "run")
    assert logged("Loss/explained_variance") == pytest.approx([1 - 1 / 9])


@pytest.mark.parametrize("lr, clipped", [(0.0, False), (1e-2, True)])
def test_logs_clip_fraction(lr, clipped):
    PPO(vec(), timesteps_per_batch=8, lr=lr, target_kl=1e9).learn(16, "run")
    fractions = logged("Loss/clip_fraction")
    assert len(fractions) == 2 and all(0 <= f <= 1 for f in fractions)
    assert (fractions[0] > 0) == clipped
