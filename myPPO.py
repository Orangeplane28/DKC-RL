from collections import Counter
from cnn import actor, critic
import numpy as np
from torch.utils.tensorboard import SummaryWriter #record data
import gymnasium as gym
import time

import numpy as np
import time
import torch
import torch.nn as nn
from torch.optim import Adam
#from torch.distributions import MultivariateNormal for continuous
from torch.distributions import Categorical


def action_count(filepath):
    return torch.load(filepath, map_location="cpu", weights_only=False)['actor_state_dict']['cnn.fc2.weight'].shape[0]


class PPO:
    def __init__(self, env, frame_skip=1, **hyperparameters):
        #intialize hyperparameters
        self._init_hyperparameters(hyperparameters)
        self.frame_skip = frame_skip  #timesteps, checkpoints and the LR schedule count emulator frames
        #Environment: a vector env for learn(), a single env is enough for get_action()
        self.env = env
        self.num_envs = getattr(env, "num_envs", 1)
        self.obs = None  #carried over between rollouts
        self.act_dim = getattr(env, "single_action_space", env.action_space).n
        #Initialize actor and critic networks -> input channels = 4 stacked frames
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.actor = actor(input_channels=4, action_dim=self.act_dim).to(self.device)
        self.critic = critic(input_channels=4).to(self.device)

        #Initialize optimizers
        self.actor_optim = Adam(self.actor.parameters(), lr=self.lr, eps=1e-5)
        self.critic_optim = Adam(self.critic.parameters(), lr=self.lr, eps=1e-5)

        #tracking
        self.logger = {
            'delta_t': 0,
            'timesteps': 0,
            'iterations': 0,
            'batch_lens': [],
            'batch_rets': [],
            'batch_best_x': [],
            'reward_parts': Counter(),
        }

    def _init_hyperparameters(self, hyperparameters):
        #hyperparameters
        self.timesteps_per_batch = 2048  # Timesteps per batch
        self.n_updates_per_iteration = 4  # Number of epochs per batch
        self.lr = 2.5e-4  #Learning rate
        self.gamma = 0.99  #Discount factor
        self.clip = 0.2  #PPO clip parameter
        self.lam = 0.95  #Lambda for GAE
        self.num_minibatches = 4  #Number of minibatches
        self.ent_coef = 0.01  #Entropy coefficient
        self.max_grad_norm = 0.5  #Gradient clipping
        self.target_kl = 0.02  #Target KL divergence for early stopping
        self.checkpoint_every = 500000  #Timesteps between checkpoints
        self.num_envs = 1  #emulator processes, built by make_vec_env; learn() uses env.num_envs
        self.eval_every = 0  #Timesteps between periodic evaluations, 0 = never
        self.render = False  #render
        for param, val in hyperparameters.items():
            if not hasattr(self, param):
                raise TypeError(f"unknown hyperparameter: {param}")
            setattr(self, param, val)

    def _process_observation(self, obs):
        if isinstance(obs, np.ndarray):
            #squeeze if last dimension if = 1
            if obs.shape[-1] == 1:
                obs = obs.squeeze(-1)  #(4, 84, 84, 1) -> (4, 84, 84)
            #to tensor
            obs = torch.as_tensor(obs, dtype=torch.float, device=self.device) / 255.0  #-> [0, 1]

        return obs

    def get_action(self, obs, deterministic=False):
        #action from actor network
        #get step observation
        obs = self._process_observation(obs)

        #action logits from actor
        logits = self.actor(obs)

        #categorical distribution
        dist = Categorical(logits=logits)

        #Sample action:
        action = torch.argmax(logits, dim=-1) if deterministic else dist.sample()  #integer 0-6 -> DKC has 7 possible actions from wrapper
        log_prob = dist.log_prob(action)

        return action.item(), log_prob.detach()

    def evaluate(self, batch_obs, batch_acts):
        #critic network for value V in observation of timestep k in batch_obs
        V = self.critic(batch_obs).squeeze()

        #get log probs of actions
        mean = self.actor(batch_obs)
        dist = Categorical(logits=mean) #categorical distribution
        log_probs = dist.log_prob(batch_acts)

        return V, log_probs, dist.entropy() #entropy = how unpredictable

    @torch.no_grad()
    def rollout(self):
        #timesteps_per_batch agent steps across all envs; unfinished episodes carry over to the next rollout
        T, N = self.timesteps_per_batch // self.num_envs, self.num_envs
        batch_obs = torch.zeros((T, N, 4, 84, 84), dtype=torch.uint8, device=self.device)  #uint8, a float batch is 4x bigger
        batch_acts = torch.zeros((T, N), dtype=torch.long, device=self.device)
        batch_log_probs, batch_vals, batch_rews, batch_final_vals = torch.zeros((4, T, N), device=self.device)
        batch_terms, batch_truncs = torch.zeros((2, T, N), dtype=torch.bool, device=self.device)
        batch_lens, batch_rets, batch_best_x = [], [], []  #episodes finished in this batch
        reward_parts = Counter()
        if self.obs is None:
            self.obs, _ = self.env.reset()
            self.ep_lens, self.ep_rets, self.ep_parts = np.zeros(N, int), np.zeros(N), [Counter() for _ in range(N)]

        for t in range(T): #ALGORITHM STEP 2-3: collect data by running the policy
            if self.render:
                self.env.render()
            obs = self._process_observation(self.obs)
            dist = Categorical(logits=self.actor(obs))
            action = dist.sample()
            batch_obs[t] = torch.as_tensor(self.obs.squeeze(-1), device=self.device)
            batch_acts[t], batch_log_probs[t] = action, dist.log_prob(action)
            batch_vals[t] = self.critic(obs).flatten()

            self.obs, rew, terminated, truncated, info = self.env.step(action.cpu().numpy())
            batch_rews[t] = torch.as_tensor(rew, device=self.device)
            batch_terms[t] = torch.as_tensor(terminated, device=self.device)
            batch_truncs[t] = torch.as_tensor(truncated, device=self.device)
            self.ep_lens += 1
            self.ep_rets += rew
            for i in range(N):
                #autoreset has already replaced the obs and info of a finished env; its last step is in final_*
                done = terminated[i] or truncated[i]
                step_info = info["final_info"] if done else info
                self.ep_parts[i].update({k: v[i] for k, v in step_info["reward_parts"].items()})
                if truncated[i] and not terminated[i]:
                    batch_final_vals[t, i] = self.critic(self._process_observation(info["final_obs"][i])).item()
                if done:
                    batch_lens.append(self.ep_lens[i])
                    batch_rets.append(self.ep_rets[i])
                    batch_best_x.append(step_info["best_x"][i])
                    reward_parts.update(self.ep_parts[i])
                    self.ep_lens[i], self.ep_rets[i], self.ep_parts[i] = 0, 0.0, Counter()
        last_vals = self.critic(self._process_observation(self.obs)).flatten()  #bootstrap at the batch edge

        self.logger['batch_lens'] = batch_lens
        self.logger['batch_rets'] = batch_rets
        self.logger['batch_best_x'] = batch_best_x
        self.logger['reward_parts'] = reward_parts

        return batch_obs, batch_acts, batch_log_probs, batch_rews, batch_vals, batch_terms, batch_truncs, batch_final_vals, last_vals

    def calculate_gae(self, rews, vals, terms, truncs, final_vals, last_vals):
        #all (T, N); a truncated step bootstraps from V(final obs), a terminated one from 0, the batch edge from last_vals
        advantages = torch.zeros_like(rews)
        last_advantage = 0
        for t in reversed(range(len(rews))):
            next_vals = vals[t + 1] if t + 1 < len(rews) else last_vals
            next_vals = torch.where(truncs[t], final_vals[t], next_vals) * ~terms[t]
            #TD Residue, how surprising is next state value according to current V
            delta = rews[t] + self.gamma * next_vals - vals[t]
            last_advantage = delta + self.gamma * self.lam * ~(terms[t] | truncs[t]) * last_advantage
            advantages[t] = last_advantage
        return advantages.flatten(), (advantages + vals).flatten()



    def learn(self, totalTimesteps, run_dir, callback=None, evaluate=None):
        #evaluate(agent) returns a dict of scalars, logged under Eval/ every eval_every timesteps
        self.writer = SummaryWriter(run_dir)
        timesN = self.logger['timesteps']
        iN = self.logger['iterations']  #Iterations and timesteps run so far, nonzero after a resume
        next_checkpoint = (timesN // self.checkpoint_every + 1) * self.checkpoint_every
        next_eval = (timesN // self.eval_every + 1) * self.eval_every if evaluate and self.eval_every else float("inf")
        while timesN < totalTimesteps:
            #ALGORITHM STEP 3: collect data with actor policy
            batch_obs, batch_acts, batch_log_probs, *gae_inputs = self.rollout()
            batch_obs, batch_acts, batch_log_probs = batch_obs.flatten(0, 1), batch_acts.flatten(), batch_log_probs.flatten()

            #number of timesteps this batch
            timesN += batch_acts.numel() * self.frame_skip  #slightly over: an episode's last step can be cut short
            iN += 1
            #logger
            self.logger['timesteps'] = timesN
            self.logger['iterations'] = iN

            #ALGORITHM STEP 4 and 5: calculate advantage function and returns
            Ak, batch_retn = self.calculate_gae(*gae_inputs)
            explained_var = 1 - Ak.var() / batch_retn.var()  #Ak = returns - V
            #normalize for the policy loss only, the critic regresses on raw returns
            Ak = (Ak - Ak.mean()) / (Ak.std() + 1e-10)

            #update policy
            step = batch_obs.size(0)
            inds = np.arange(step)
            clip_fracs = []
            for _ in range(self.n_updates_per_iteration):
                np.random.shuffle(inds)

                #learning rate annealing
                frac = (timesN - 1.0) / totalTimesteps
                new_lr = self.lr * (1.0 - frac)
                new_lr = max(new_lr, 0.0)

                self.actor_optim.param_groups[0]["lr"] = new_lr
                self.critic_optim.param_groups[0]["lr"] = new_lr

                #optimize PPO using minibatches, even split so no 1-sample leftover can trip the KL stop
                for idx in np.array_split(inds, self.num_minibatches):
                    mini_obs = batch_obs[idx].float() / 255.0
                    mini_acts = batch_acts[idx]
                    mini_log_prob = batch_log_probs[idx]
                    mini_advantage = Ak[idx]
                    mini_retn = batch_retn[idx]

                    #evaluate current policy
                    V, curr_log_probs, entropy = self.evaluate(mini_obs, mini_acts)

                    #Probability ratio between new and old policy
                    logratios = curr_log_probs - mini_log_prob
                    ratios = torch.exp(logratios)
                    clip_fracs.append(((ratios - 1).abs() > self.clip).float().mean().item())

                    #estimate and clip KL Divergence = difference in policy distribution
                    approx_kl = ((ratios - 1) - logratios).mean()
                    if approx_kl > self.target_kl:
                        break

                    #Calculate surrogate losses (unclipped and clipped)
                    surr1 = ratios * mini_advantage
                    surr2 = torch.clamp(ratios, 1 - self.clip, 1 + self.clip) * mini_advantage

                    #losses ->
                    #AlGORITHM STEP 6: update policy function with CLIP
                    actor_loss = (-torch.min(surr1, surr2)).mean()
                    #add entropy for better exploration
                    entropy_loss = entropy.mean()
                    actor_loss = actor_loss - self.ent_coef * entropy_loss

                    #AlGORITHM STEP 7: value function by regression on MSE
                    critic_loss = nn.MSELoss()(V.squeeze(), mini_retn.squeeze())

                    #Actor -> Calculate gradients and backwards propagation
                    self.actor_optim.zero_grad()
                    actor_loss.backward()
                    #clip gradient, gradient too big = hinder convergence
                    nn.utils.clip_grad_norm_(self.actor.parameters(), self.max_grad_norm)
                    self.actor_optim.step()

                    #Critic -> Calculate gradients and backward propagation
                    self.critic_optim.zero_grad()
                    critic_loss.backward()
                    #norm of gradient, and clipped if too big
                    nn.utils.clip_grad_norm_(self.critic.parameters(), self.max_grad_norm)
                    self.critic_optim.step()

                #log in tensorflow
                self.writer.add_scalar('Loss/actor_loss', actor_loss.item(), timesN)
                self.writer.add_scalar('Loss/critic_loss', critic_loss.item(), timesN)
                self.writer.add_scalar('Loss/entropy', entropy_loss.item(), timesN)
                self.writer.add_scalar('Loss/approx_kl', approx_kl.item(), timesN)
                self.writer.add_scalar('Train/learning_rate', new_lr, timesN)

                if approx_kl > self.target_kl:
                    break
            self.writer.add_scalar('Loss/explained_variance', explained_var.item(), timesN)
            self.writer.add_scalar('Loss/clip_fraction', np.mean(clip_fracs), timesN)
            #progress
            self._log_summary()
            if callback:
                callback(self)

            #timesN moves in whole batches, so it rarely lands exactly on the interval
            if timesN >= next_checkpoint:
                next_checkpoint += self.checkpoint_every
                self.save(f"{run_dir}/ckpt_{timesN}.pth")
            if timesN >= next_eval:
                next_eval += self.eval_every
                for tag, value in evaluate(self).items():
                    self.writer.add_scalar(f'Eval/{tag}', value, timesN)
        self.writer.close()

    #methods for convenience, not too important
    def _log_summary(self):
        """Print training summary"""
        delta_t = self.logger['timesteps']
        i_so_far = self.logger['iterations']
        print(f"Iteration {i_so_far}, timesteps {delta_t:,}, {len(self.logger['batch_lens'])} episodes finished")
        self.writer.add_scalar('Train/iterations', i_so_far, delta_t)
        if not self.logger['batch_lens']: #long episodes can span several batches
            return
        avg_ep_lens = np.mean(self.logger['batch_lens'])
        avg_ep_rews = np.mean(self.logger['batch_rets'])
        print(f"Average Episodic Length: {avg_ep_lens:.2f}, Return: {avg_ep_rews:.2f}, Furthest x: {max(self.logger['batch_best_x'])}")

        #IMPORTANT: to save logs in tenserflow
        self.writer.add_scalar('Train/avg_episode_reward', avg_ep_rews, delta_t)
        self.writer.add_scalar('Train/avg_episode_length', avg_ep_lens, delta_t)
        self.writer.add_scalar('Train/furthest_x_max', max(self.logger['batch_best_x']), delta_t)
        self.writer.add_scalar('Train/furthest_x_mean', np.mean(self.logger['batch_best_x']), delta_t)
        for part, rew in self.logger['reward_parts'].items(): #per episode, sums to avg_episode_reward
            self.writer.add_scalar(f'Reward/{part}', rew / len(self.logger['batch_lens']), delta_t)

    def save(self, filepath):
        """Save model checkpoint"""
        torch.save({
            'actor_state_dict': self.actor.state_dict(),
            'critic_state_dict': self.critic.state_dict(),
            'actor_optim_state_dict': self.actor_optim.state_dict(),
            'critic_optim_state_dict': self.critic_optim.state_dict(),
            'timesteps': self.logger['timesteps'],
            'iterations': self.logger['iterations'],
            'rng': {'numpy': np.random.get_state(), 'torch': torch.get_rng_state(),
                    'cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []},
        }, filepath)
        print(f"✓ Model saved to {filepath}")

    def load(self, filepath, resume=False):
        """Load model checkpoint; resume also restores the step count (and with it the LR schedule) and RNG states"""
        checkpoint = torch.load(filepath, map_location=self.device, weights_only=False)
        self.actor.load_state_dict(checkpoint['actor_state_dict'])
        self.critic.load_state_dict(checkpoint['critic_state_dict'])
        self.actor_optim.load_state_dict(checkpoint['actor_optim_state_dict'])
        self.critic_optim.load_state_dict(checkpoint['critic_optim_state_dict'])
        if resume:
            self.logger['timesteps'], self.logger['iterations'] = checkpoint['timesteps'], checkpoint['iterations']
            rng = checkpoint['rng']
            np.random.set_state(rng['numpy'])
            torch.set_rng_state(rng['torch'].cpu())
            torch.cuda.set_rng_state_all([s.cpu() for s in rng['cuda']])
        print(f"✓ Model loaded from {filepath}")
