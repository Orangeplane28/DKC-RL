import gymnasium as gym
import numpy as np
import pytest
from gymnasium import spaces

import makeenviornment
from ActionDWrapper import ActionDWrapper

BUTTONS = ['B', 'Y', 'SELECT', 'START', 'UP', 'DOWN', 'LEFT', 'RIGHT', 'A', 'X', 'L', 'R']


class FakeRetro(gym.Env):
    observation_space = spaces.Box(0, 255, (224, 256, 3), np.uint8)
    action_space = spaces.MultiBinary(12)
    buttons = BUTTONS

    def __init__(self, xs=(54,), lives=(5,), scores=(0,)):
        self.xs, self.lives, self.scores = xs, lives, scores

    def _at(self, seq):
        return seq[min(self.t, len(seq) - 1)]

    def _info(self):
        return {"lives": self._at(self.lives), "score": self._at(self.scores)}

    def get_ram(self):
        ram = np.zeros(0x20000, np.uint8)
        x = self._at(self.xs)
        ram[0x0B1B], ram[0x0B1C] = x % 256, x // 256
        return ram

    def reset(self, seed=None, options=None):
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
    assert steps == 3000


@pytest.mark.parametrize("action, pressed", enumerate(
    [set(), {"RIGHT"}, {"LEFT"}, {"B"}, {"RIGHT", "B"}, {"Y"}, {"RIGHT", "Y"}]))
def test_action_mapping(action, pressed):
    out = ActionDWrapper(FakeRetro()).action(action)
    assert {b for b, on in zip(BUTTONS, out) if on} == pressed
