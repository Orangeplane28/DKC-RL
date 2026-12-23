from collections import Counter
from functools import partial
import signal
import retro
import gymnasium as gym
from gymnasium.wrappers import FrameStackObservation as FrameStack
from gymnasium.wrappers import TimeLimit
from ActionDWrapper import ActionDWrapper
from Preprocess import PreprocessFrame
from TheRewards import TheRewards

def make_dkc_env(
    state="1Player.CongoJungle.JungleHijinks.Level1",
    scenario="scenario.json",
    width=84,
    height=84,
    frame_stack=4,
    max_episode_steps=6000,
    frame_skip=1,
    noop_max=0,
    n_actions=8,
    render_mode= None,
    **reward): #reward settings go to TheRewards

    env = retro.make(
        game="DonkeyKongCountry-Snes-v0",
        state=state,
        #scenario=scenario,
        render_mode=render_mode
    )
    env = ActionDWrapper(env, n_actions)
    env = TheRewards(env, **reward)  #below the frame skip, so rewards, idle_threshold and the time limit count frames
    env = TimeLimit(env, max_episode_steps=max_episode_steps)
    env = FrameSkip(env, frame_skip)
    env = PreprocessFrame(env, width, height)
    env = FrameStack(env, frame_stack) #AI sees velocity
    env = NoopReset(env, noop_max)
    return env

class NoopReset(gym.Wrapper):
    #the emulator is deterministic, so random no-op starts are what varies the episodes
    def __init__(self, env, noop_max):
        super().__init__(env)
        self.noop_max = noop_max

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        for _ in range(self.np_random.integers(self.noop_max + 1)):
            obs, _, terminated, truncated, _ = self.env.step(0)
            if terminated or truncated:
                obs, info = self.env.reset()
        return obs, info

class FrameSkip(gym.Wrapper):
    def __init__(self, env, skip):
        super().__init__(env)
        self.skip = skip

    def step(self, action):
        total, parts = 0.0, Counter()
        for _ in range(self.skip):
            obs, rew, terminated, truncated, info = self.env.step(action)
            total += rew
            parts.update(info["reward_parts"])
            if terminated or truncated:
                break
        info["reward_parts"] = dict(parts)
        return obs, total, terminated, truncated, info

def make_vec_env(cfg):
    #one emulator per process; same-step autoreset keeps the final obs for the truncation bootstrap
    fns = [partial(make_dkc_env, **cfg["env"], **cfg["reward"])] * cfg["ppo"]["num_envs"]
    handler = signal.signal(signal.SIGINT, signal.SIG_IGN)  #workers inherit it: Ctrl+C is for the main process, which saves first
    env = gym.vector.AsyncVectorEnv(fns, context="fork", autoreset_mode=gym.vector.AutoresetMode.SAME_STEP)
    signal.signal(signal.SIGINT, handler)
    return env

if __name__ == "__main__": #only ran from this file directly, not if imported
    env = make_dkc_env()
    obs, info = env.reset()

    try:
        for t in range(11000):
            action = env.action_space.sample()
            obs, reward, terminated, truncated, info = env.step(action)
            #env.render()

            if (t % 500) == 0:
                print(obs, reward, terminated, info)

            if terminated or truncated:
                print("Episode ended")
                obs, info = env.reset()

    finally:
        env.close()
        print("Closed env.")
