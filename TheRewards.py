import gymnasium as gym
import time 
class TheRewards(gym.RewardWrapper):
    def __init__(self,env, score_w = 10.00, backwards_penalty = -0.5, death_penalty = -150.00, time_penalty = -0.05, idle_threshold = 180.0, idle_penalty = -0.05, section_px = 40, section_reward = 6.0):
        super().__init__(env)

        self.score_w = score_w
        self.death_penalty = death_penalty
        self.time_penalty = time_penalty
        self.idle_threshold = idle_threshold
        self.idle_penalty = idle_penalty
        self.backwards_penalty = backwards_penalty
        self.section_px = section_px
        self.section_reward = section_reward

        self.prev_score = 0
        self.prev_lives = None
        self.steps_since_score = 0
        self.x_addr = 0x0B1B
        self.next_section = None
        self.x_best = None
        self.prev_x = 0

    def _x(self):
        ram = self.env.unwrapped.get_ram()
        return int(ram[self.x_addr]) + 256 * int(ram[self.x_addr + 1])

    def reset(self, **kwargs): #kwargs = keyword argument for seed and options
        obs, info = self.env.reset(**kwargs)
        self.prev_score = info.get("score", 0)
        self.prev_lives = info.get("lives", None)
        self.next_section = None
        self.x_best = None
        self.prev_x = 0
        self.steps_since_score = 0
        return obs, info

    def step(self, action):
        out = self.env.step(action)
        obs, reward, terminated, truncated, info = out
        parts = dict.fromkeys(("score", "death", "left", "section", "idle", "time"), 0.0)

        score = info.get("score", 0)
        score_delta = (score - self.prev_score)

        if (score_delta < 0): #score resets, goes back to 0 after 255. edge cases if negative as well
            score_delta = 0
        #reward score increase
        if (score_delta > 0):
            parts["score"] = score_delta * self.score_w
            self.steps_since_score = 0
        else:
            self.steps_since_score += 1 #idle

        #death penalty
        lives = info.get("lives", None)
        if (self.prev_lives is not None and lives is not None and lives < self.prev_lives):
            parts["death"] = self.death_penalty
            self.steps_since_score = 0
            terminated = True  #I want DK to finish level without dying, ending bad runs early on

        #backwards penalty, based on discrete output 2 = LEFT
        if (action == 2):
            parts["left"] = self.backwards_penalty

        #pays once per new section_px stretch; at most one per step guards against bad RAM reads
        x = self._x()
        if x > 10000: #bonus rooms have their own x range (27900+ seen), the level ends before 4900
            x = self.prev_x
        if self.next_section is None:
            self.next_section = (x // self.section_px + 1) * self.section_px
            self.x_best = x
        if x >= self.next_section:
            parts["section"] = self.section_reward
            self.next_section = (x // self.section_px + 1) * self.section_px
        self.x_best = max(self.x_best, x)
        info["x"], info["best_x"] = x, self.x_best

        #leaving the level (x >= 4400) for the map resets x
        info["completed"] = not terminated and self.prev_x - x > 4000
        terminated = terminated or info["completed"]
        self.prev_x = x

        #idle penalty
        if self.steps_since_score >= self.idle_threshold:
            parts["idle"] = self.idle_penalty
        self.prev_score = info.get("score",0)
        self.prev_lives = lives

        #time penalty
        parts["time"] = self.time_penalty
        info["reward_parts"] = parts
        return obs, sum(parts.values()), terminated, truncated, info
