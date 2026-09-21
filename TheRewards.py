import gymnasium as gym
import time 
class TheRewards(gym.RewardWrapper):
    def __init__(self,env, score_w = 10.00, backwards_penalty = -0.5, death_penalty = -150.00, time_penalty = -0.05, idle_threshold = 180.0, idle_penalty = -0.05):
        super().__init__(env)

        self.score_w = score_w
        self.death_penalty = death_penalty
        self.time_penalty = time_penalty
        self.idle_threshold = idle_threshold
        self.idle_penalty = idle_penalty
        self.backwards_penalty = backwards_penalty

        self.prev_score = 0
        self.prev_lives = None
        self.steps_since_score = 0

    def reset(self, **kwargs): #kwargs = keyword argument for seed and options
        obs, info = self.env.reset(**kwargs)
        self.prev_score = info.get("score", 0)
        self.prev_lives = info.get("lives", None)
        self.steps_since_score = 0
        return obs, info

    def step(self, action):
        out = self.env.step(action)
        obs, reward, terminated, truncated, info = out
        total = 0

        score = info.get("score", 0)
        score_delta = (score - self.prev_score)

        if (score_delta < 0): #score resets, goes back to 0 after 255. edge cases if negative as well
            score_delta = 0
        #reward score increase
        if (score_delta > 0):
            total =  score_delta * self.score_w
            self.steps_since_score = 0
        else:
            self.steps_since_score += 1 #idle

        #death penalty
        lives = info.get("lives", None)
        if (self.prev_lives is not None and lives is not None and lives < self.prev_lives):
            total += self.death_penalty
            self.steps_since_score = 0
            terminated = True  #I want DK to finish level without dying, ending bad runs early on

	#backwards penalty, based on discrete output 2 = LEFT
        if (action == 2):
            total += self.backwards_penalty

        #idle penalty
        if self.steps_since_score >= self.idle_threshold:
            total += self.idle_penalty
        self.prev_score = info.get("score",0)
        self.prev_lives = lives

        #time penalty
        total += self.time_penalty
        return obs, total + reward, terminated, truncated, info
