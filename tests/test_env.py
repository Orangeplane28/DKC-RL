import gymnasium as gym
import numpy as np
import pytest
from gymnasium import spaces

import makeenviornment
from ActionDWrapper import ActionDWrapper
from experiment import load_config
from TheRewards import TheRewards

BUTTONS = ['B', 'Y', 'SELECT', 'START', 'UP', 'DOWN', 'LEFT', 'RIGHT', 'A', 'X', 'L', 'R']


class FakeRetro(gym.Env):
    observation_space = spaces.Box(0, 255, (224, 256, 3), np.uint8)
    action_space = spaces.MultiBinary(12)
    buttons = BUTTONS

    def __init__(self, xs=(54,), lives=(5,), scores=(0,), dk_xs=None, maps=(0,), leads=(1,)):
        self.xs, self.lives, self.scores, self.maps, self.leads = xs, lives, scores, maps, leads
        self.dk_xs = xs if dk_xs is None else dk_xs

    def _at(self, seq):
        return seq[min(self.t, len(seq) - 1)]

    def _info(self):
        return {"lives": self._at(self.lives), "score": self._at(self.scores)}

    def get_ram(self):
        ram = np.zeros(0x20000, np.uint8)
        x, dk_x = self._at(self.xs), self._at(self.dk_xs)
        ram[0x00C5], ram[0x00C6] = x % 256, x // 256
        ram[0x0B1B], ram[0x0B1C] = dk_x % 256, dk_x // 256
        ram[0x0B8E] = self._at(self.maps)
        ram[0x056F] = self._at(self.leads)
        return ram

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.t = 0
        return np.zeros((224, 256, 3), np.uint8), self._info()

    def step(self, action):
        self.t += 1
        return np.zeros((224, 256, 3), np.uint8), 99.0, False, False, self._info()


def test_dkc_env_pipeline(monkeypatch):
    made = {}
    monkeypatch.setattr(makeenviornment.retro, "make", lambda **kw: made.update(kw) or FakeRetro())
    env = makeenviornment.make_dkc_env()
    assert made["game"] == "DonkeyKongCountry-Snes-v0"
    assert made["state"] == "1Player.CongoJungle.JungleHijinks.Level1"

    obs, _ = env.reset()
    assert obs.shape == env.observation_space.shape == (4, 84, 84, 1)
    steps, truncated = 0, False
    while not truncated:
        _, _, terminated, truncated, _ = env.step(1)
        assert not terminated
        steps += 1
    assert steps == 6000


@pytest.mark.parametrize("action, pressed", enumerate(
    [set(), {"RIGHT"}, {"LEFT"}, {"B"}, {"RIGHT", "B"}, {"Y"}, {"RIGHT", "Y"}, {"RIGHT", "Y", "B"}]))
def test_action_mapping(action, pressed):
    out = ActionDWrapper(FakeRetro()).action(action)
    assert {b for b, on in zip(BUTTONS, out) if on} == pressed


def test_old_action_set():
    env = ActionDWrapper(FakeRetro(), n_actions=7)
    assert env.action_space.n == 7 and ActionDWrapper(FakeRetro()).action_space.n == 8
    with pytest.raises(IndexError):
        env.action(7)


def run(env, actions):
    env.reset()
    return [env.step(a)[1] for a in actions]


def test_section_pays_once():
    # 80 crossed, back below it, 80 crossed again, then 120
    env = TheRewards(FakeRetro(xs=[54, 54, 81, 70, 85, 121]))
    assert run(env, [1] * 5) == pytest.approx([-0.05, 5.95, -0.05, -0.05, 5.95])


def test_jump_over_several_sections_pays_one():
    env = TheRewards(FakeRetro(xs=[54, 54, 300, 301, 320]))
    assert run(env, [1] * 4) == pytest.approx([-0.05, 5.95, -0.05, 5.95])


def test_reset_clears_section_state():
    env = TheRewards(FakeRetro(xs=[54, 54, 81]))
    assert run(env, [1] * 2) == run(env, [1] * 2) == pytest.approx([-0.05, 5.95])


def test_x_reads_16_bits():
    env = TheRewards(FakeRetro(xs=[54, 600, 500]))
    env.reset()
    env.step(1)
    info = env.step(1)[4]
    assert (info["x"], info["best_x"]) == (500, 600)


def test_score_death_and_left():
    env = TheRewards(FakeRetro(lives=[5, 5, 5, 5, 4], scores=[254, 255, 0, 0, 0]))
    env.reset()
    assert env.step(1)[1] == pytest.approx(9.95)
    assert env.step(1)[1] == pytest.approx(-0.05)  # score wraps 255 -> 0
    assert env.step(2)[1] == pytest.approx(-0.55)
    _, reward, terminated, _, _ = env.step(1)
    assert reward == pytest.approx(-150.05) and terminated


def test_reward_parts_sum_to_reward():
    env = TheRewards(FakeRetro(xs=[54, 54, 81], lives=[5, 5, 4], scores=[0, 0, 2]), idle_threshold=1)
    env.reset()
    assert env.step(2)[4]["reward_parts"] == {"score": 0, "death": 0, "left": -0.5, "section": 0, "idle": -0.05, "time": -0.05, "kong_loss": 0, "completion": 0}
    _, reward, _, _, info = env.step(1)
    assert info["reward_parts"] == {"score": 20, "death": -150, "left": 0, "section": 6, "idle": 0, "time": -0.05, "kong_loss": 0, "completion": 0}
    assert reward == pytest.approx(-124.05)


def test_completing_the_level_terminates_without_bonus():
    env = TheRewards(FakeRetro(xs=[54, 5280, 5290, 0, 0], maps=[0, 0, 0, 0, 1]))
    env.reset()
    for _ in range(3):
        _, _, terminated, _, info = env.step(1)
        assert not terminated and not info["completed"]
    _, reward, terminated, truncated, info = env.step(1)
    assert terminated and info["completed"] and not truncated
    assert reward == pytest.approx(-0.05)
    assert info["best_x"] == 5290

    env.reset()
    assert not env.step(1)[2]


def test_x_drop_without_the_map_is_not_a_completion():
    env = TheRewards(FakeRetro(xs=[54, 4450, 104, 0]))
    env.reset()
    assert not any(env.step(1)[4]["completed"] for _ in range(3))


def test_death_on_the_map_step_is_not_a_completion():
    env = TheRewards(FakeRetro(xs=[54, 4450, 0], lives=[5, 5, 4], maps=[0, 0, 1]))
    env.reset()
    env.step(1)
    _, reward, terminated, _, info = env.step(1)
    assert terminated and not info["completed"]
    assert reward == pytest.approx(-150.05)


def test_progress_counts_after_dk_is_lost():
    # DK's x freezes at 3038 after the hit; Diddy's keeps going and finishes the level
    env = TheRewards(FakeRetro(xs=[2990, 3000, 3050, 3090, 0], dk_xs=[3000, 3038], maps=[0, 0, 0, 0, 1]))
    env.reset()
    rewards = [env.step(1)[1] for _ in range(3)]
    assert rewards == pytest.approx([-0.05, 5.95, 5.95])
    _, _, terminated, _, info = env.step(1)
    assert terminated and info["completed"] and info["best_x"] == 3090


def test_side_room_holds_x():
    # Kong's Banana Hoard: DK's x reads ~45300 while Diddy's reads 176
    env = TheRewards(FakeRetro(xs=[54, 100, 176, 176, 120], dk_xs=[54, 100, 45328, 45241, 130]))
    env.reset()
    infos = [env.step(1)[4] for _ in range(4)]
    assert [i["x"] for i in infos] == [100, 100, 100, 120]
    assert [i["reward_parts"]["section"] for i in infos] == [0, 0, 0, 6]
    assert not any(i["completed"] for i in infos)


def test_frame_skip_sums_frames_and_the_time_limit_counts_frames(monkeypatch):
    fake = FakeRetro(xs=[54, 54, 81])
    monkeypatch.setattr(makeenviornment.retro, "make", lambda **kw: fake)
    env = makeenviornment.make_dkc_env(frame_skip=4, max_episode_steps=10, idle_threshold=6)
    env.reset()
    steps = [env.step(2) for _ in range(3)]
    assert fake.t == 10 and [s[3] for s in steps] == [False, False, True]
    assert steps[0][4]["reward_parts"] == pytest.approx({"score": 0, "death": 0, "left": -2, "section": 6, "idle": 0, "time": -0.2, "kong_loss": 0, "completion": 0})
    assert [s[1] for s in steps] == pytest.approx([3.8, -2.35, -1.2])  # idle pays from the 6th frame


def test_frame_skip_stops_on_death(monkeypatch):
    fake = FakeRetro(lives=[5, 5, 4])
    monkeypatch.setattr(makeenviornment.retro, "make", lambda **kw: fake)
    env = makeenviornment.make_dkc_env(frame_skip=4)
    env.reset()
    _, reward, terminated, _, _ = env.step(1)
    assert terminated and fake.t == 2 and reward == pytest.approx(-150.1)


def test_noop_starts_are_random_and_seeded(monkeypatch):
    fake = FakeRetro()
    monkeypatch.setattr(makeenviornment.retro, "make", lambda **kw: fake)
    env = makeenviornment.make_dkc_env(noop_max=30, frame_skip=2)

    def starts(seed):
        env.reset(seed=seed)
        return [fake.t] + [env.reset() and fake.t for _ in range(19)]

    first = starts(0)
    assert first == starts(0) != starts(1)
    assert len(set(first)) > 5 and all(t % 2 == 0 and t <= 60 for t in first)


def test_no_noops_by_default(monkeypatch):
    fake = FakeRetro()
    monkeypatch.setattr(makeenviornment.retro, "make", lambda **kw: fake)
    env = makeenviornment.make_dkc_env()
    assert all(env.reset() and fake.t == 0 for _ in range(5))


def test_vec_env_autoresets_and_keeps_the_final_obs(monkeypatch):
    monkeypatch.setattr(makeenviornment.retro, "make", lambda **kw: FakeRetro(xs=[54, 54, 81]))  # forked workers see it
    env = makeenviornment.make_vec_env(load_config(["ppo.num_envs=2", "env.max_episode_steps=3", "env.frame_skip=1", "env.noop_max=0"]))
    env.reset(seed=0)
    rewards = [env.step(np.array([1, 1]))[1] for _ in range(2)]
    obs, reward, terminated, truncated, info = env.step(np.array([1, 1]))
    env.close()
    assert obs.shape == (2, 4, 84, 84, 1) and truncated.all() and not terminated.any()
    assert info["final_obs"][1].shape == (4, 84, 84, 1) and list(info["final_info"]["best_x"]) == [81, 81]
    assert np.concatenate(rewards + [reward]) == pytest.approx([-0.05, -0.05, 5.95, 5.95, -0.05, -0.05])


def test_section_reward_is_configurable(monkeypatch):
    monkeypatch.setattr(makeenviornment.retro, "make", lambda **kw: FakeRetro(xs=[54, 54, 81]))
    assert run(makeenviornment.make_dkc_env(section_reward=0), [1] * 2) == pytest.approx([-0.05, -0.05])


def test_reward_v3_is_off_by_default():
    env = TheRewards(FakeRetro(xs=[54, 54, 81, 5290, 0], maps=[0, 0, 0, 0, 1], leads=[1, 1, 2]))
    assert run(env, [1] * 4) == pytest.approx([-0.05, 5.95, 5.95, -0.05])


def test_completion_bonus_is_paid_once():
    env = TheRewards(FakeRetro(xs=[54, 54, 5290, 0], maps=[0, 0, 0, 1]), section_reward=0, completion_bonus=200)
    env.reset()
    steps = [env.step(1) for _ in range(3)]
    assert [s[1] for s in steps] == pytest.approx([-0.05, -0.05, 199.95])
    assert steps[2][2] and steps[2][4]["reward_parts"]["completion"] == 200


def test_kong_loss_is_paid_once_without_a_life_lost():
    env = TheRewards(FakeRetro(leads=[1, 1, 2, 2, 2]), kong_loss_penalty=-50)
    env.reset()
    infos = [env.step(1)[4] for _ in range(4)]
    assert [i["reward_parts"]["kong_loss"] for i in infos] == [0, -50, 0, 0]
    assert [i["kong_lost"] for i in infos] == [False, True, False, False]


def test_no_kong_loss_on_the_step_a_life_is_lost():
    env = TheRewards(FakeRetro(lives=[5, 5, 4], leads=[1, 1, 2]), kong_loss_penalty=-50)
    env.reset()
    env.step(1)
    _, reward, terminated, _, info = env.step(1)
    assert terminated and not info["kong_lost"] and reward == pytest.approx(-150.05)


def test_idle_counter_resets_on_progress_instead_of_score():
    # x rises for 3 frames, then stalls; bananas keep coming but don't count as activity
    xs, scores = [54, 60, 70, 80, 80, 80, 80], [0, 1, 2, 3, 4, 5, 6]
    idle = lambda env: [s[4]["reward_parts"]["idle"] for s in (env.step(1) for _ in range(6))]
    env = TheRewards(FakeRetro(xs=xs, scores=scores), idle_threshold=2, idle_on_progress=True)
    env.reset()
    assert idle(env) == [0, 0, 0, 0, -0.05, -0.05]
    env = TheRewards(FakeRetro(xs=xs, scores=[0] * 7), idle_threshold=2)
    env.reset()
    assert idle(env) == [0, -0.05, -0.05, -0.05, -0.05, -0.05]


def test_scale_multiplies_reward_and_parts():
    env = TheRewards(FakeRetro(xs=[54, 54, 81]), scale=0.1)
    env.reset()
    env.step(1)
    _, reward, _, _, info = env.step(2)
    assert reward == pytest.approx(0.545) and info["reward_parts"]["section"] == pytest.approx(0.6)
    assert sum(info["reward_parts"].values()) == pytest.approx(reward)
