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


class PPO:
    def __init__(self, env, **hyperparameters):
        #Tensorflow:
        self.writer = SummaryWriter('logs/')
        #intialize hyperparameters
        self._init_hyperparameters(hyperparameters)
        #Environment:
        self.env = env
        #frameStack(4) -> (4, 84, 84, 1)
        self.obs_shape = env.observation_space.shape
        #ActionDWrapper
        self.act_dim = env.action_space.n
        #Initialize actor and critic networks -> input channels = 4 stacked frames
        self.actor = actor(input_channels=4, action_dim=self.act_dim)
        self.critic = critic(input_channels=4)

        #Initialize optimizers
        self.actor_optim = Adam(self.actor.parameters(), lr=self.lr, eps=1e-5)
        self.critic_optim = Adam(self.critic.parameters(), lr=self.lr, eps=1e-5)

        #tracking
        self.logger = {
            'delta_t': 0,
            'timesteps': 0,
            'iterations': 0,
            'batch_lens': [],
            'batch_rews': [],
        }

    def _init_hyperparameters(self, hyperparameters):
        #hyperparameters
        self.timesteps_per_batch = 2048  # Timesteps per batch
        self.max_timesteps_per_episode = 11000  #TimeLimit
        self.n_updates_per_iteration = 4  # Number of epochs per batch
        self.lr = 2.5e-4  #Learning rate
        self.gamma = 0.99  #Discount factor
        self.clip = 0.2  #PPO clip parameter
        self.lam = 0.95  #Lambda for GAE
        self.num_minibatches = 4  #Number of minibatches
        self.ent_coef = 0.01  #Entropy coefficient
        self.max_grad_norm = 0.5  #Gradient clipping
        self.target_kl = 0.02  #Target KL divergence for early stopping
        self.render = False  #render
        for param, val in hyperparameters.items():
            setattr(self, param, val)

    def _process_observation(self, obs):
        if isinstance(obs, np.ndarray):
            #squeeze if last dimension if = 1
            if obs.ndim == 4 and obs.shape[-1] == 1:
                obs = obs.squeeze(-1)  #(4, 84, 84, 1) -> (4, 84, 84)
            #to tensor
            obs = torch.FloatTensor(obs) / 255.0  #-> [0, 1]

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

    def compute_retn(self, brews):
        #return per episode per batch
        batch_retn = []
        #for each episode, starting from last
        for ep_rews in (brews):
            dreward = 0
            ep_retn = []
            #for each timestep
            for r in reversed(ep_rews):
                dreward = r + dreward * self.gamma
                ep_retn.insert(0, dreward)
        #batch return
            batch_retn.extend(ep_retn)
        return torch.tensor(batch_retn,dtype=torch.float)

    def rollout(self):
        #Batch data
        batch_obs = []             # b_observations
        batch_acts = []            # b_actions
        batch_log_probs = []       # logarithm of probabilities for easier calculation
        batch_rews = []            # b_rewards (imediate action)
        batch_retn = []            # b_return
        batch_lens = []            # episodic lengths in batch
        batch_dones = []            #Done
        batch_vals = []             #GAE value estiamte
        batch_bootstrap_vals = []   #FIX: V(final obs) if truncated, 0 if terminated
        # Rewards this episode
        ep_rews = []
        ep_vals = []
        ep_dones = []
        # Number of timesteps run so far this batch
        t = 0
        while t < self.timesteps_per_batch: #ALGORITHM STEP 2: for k do ...
            ep_rews = []
            ep_vals = []
            ep_dones = []

            obs, _ = self.env.reset()
            done = False

            for ep_t in range(self.max_timesteps_per_episode):
                if self.render:
                    self.env.render()

                #ALGORITHM STEP 3: collect set of data by running policy
                #Increment timesteps ran
                t += 1

                #observation and step
                batch_obs.append(obs)
                action, log_prob = self.get_action(obs)
                obs_tensor = self._process_observation(obs)
                val = self.critic(obs_tensor)
                obs, rew, terminated, truncated, _ = self.env.step(action)
                done = terminated or truncated

                #collect info
                ep_rews.append(rew)
                ep_vals.append(val.flatten().item())
                ep_dones.append(done)

                batch_acts.append(action)
                batch_log_probs.append(log_prob)

                if done:
                    break

            with torch.no_grad():
                batch_bootstrap_vals.append(self.critic(self._process_observation(obs)).flatten().item() if (truncated and not terminated) else 0.0)

            #episodic length and rewards
            batch_lens.append(ep_t + 1) # plus 1 because timestep starts at 0
            batch_rews.append(ep_rews)
            batch_vals.append(ep_vals)
            batch_dones.append(ep_dones)

        processed_obs = []
        for obs in batch_obs:
            processed_obs.append(self._process_observation(obs).numpy())
        # data as tensors
        batch_obs = torch.FloatTensor(np.array(processed_obs))
        batch_acts = torch.LongTensor(batch_acts)
        batch_log_probs = torch.FloatTensor(batch_log_probs)

        #ALGORITHM STEP #4: Compute Return
        batch_retn = self.compute_retn(batch_rews)

        self.logger['batch_lens'] = batch_lens
        self.logger['batch_rews'] = batch_rews

        return batch_obs, batch_acts, batch_log_probs, batch_retn, batch_lens, batch_rews, batch_vals, batch_dones, batch_bootstrap_vals



    def calculate_gae(self, rewards, values, dones, bootstrap_vals):
        #GAE will consider immediate and loing term potential rewards, and find balance for optimal action
        batch_advantages = []
        for ep_rews, ep_vals, ep_dones, bootstrap_val in zip(rewards, values, dones, bootstrap_vals):
            advantages = []
            last_advantage = 0

            for t in reversed(range(len(ep_rews))):
                if t + 1 < len(ep_rews):
                    #TD Residue, how surprising is next state value according to current V
                    delta = ep_rews[t] + self.gamma * ep_vals[t+1] * (1 - ep_dones[t]) - ep_vals[t]
                else:
                    delta = ep_rews[t] + self.gamma * bootstrap_val - ep_vals[t]
                #GAE=
                advantage = delta + self.gamma * self.lam * (1 - ep_dones[t]) * last_advantage
                last_advantage = advantage
                advantages.insert(0, advantage)

            batch_advantages.extend(advantages)

        return torch.tensor(batch_advantages, dtype=torch.float)



    def learn(self, totalTimesteps):
        timesN = 0
        iN = 0  #Iterations and timesteps run so far
        while timesN < totalTimesteps:
            #ALGORITHM STEP 3: collect data with actor policy
            batch_obs, batch_acts, batch_log_probs, batch_retn, batch_lens, batch_rews, batch_vals, batch_dones, batch_bootstrap_vals = self.rollout()

            #number of timesteps this batch
            timesN += np.sum(batch_lens)
            iN += 1
            #logger
            self.logger['timesteps'] = timesN
            self.logger['iterations'] = iN
            #GAE with algorithm STEP 5
            with torch.no_grad():
                #value function at timestep k
                V = self.critic(batch_obs).squeeze()

            #ALGORITHM STEP 5: calculate advantage function
            Ak = self.calculate_gae(batch_rews, batch_vals, batch_dones, batch_bootstrap_vals)
            #normalize advtantage
            #Ak = (Ak - Ak.mean()) / (Ak.std() + 1e-10)
            Ak = (Ak - Ak.mean()) / (Ak.std() + 1e-10)
            batch_retn = Ak + V.detach()

            #update policy
            step = batch_obs.size(0)
            inds = np.arange(step)
            minibatch_size = step // self.num_minibatches
            #from batch size, determine minibatch to train
            for _ in range(self.n_updates_per_iteration):
                np.random.shuffle(inds)

                #learning rate annealing
                frac = (timesN - 1.0) / totalTimesteps
                new_lr = self.lr * (1.0 - frac)
                new_lr = max(new_lr, 0.0)

                self.actor_optim.param_groups[0]["lr"] = new_lr
                self.critic_optim.param_groups[0]["lr"] = new_lr

                for i in range(0, step, minibatch_size):
                    #optimize PPO using minibatches
                    end = i + minibatch_size
                    idx = inds[i:end]
                    mini_obs = batch_obs[idx]
                    mini_acts = batch_acts[idx]
                    mini_log_prob = batch_log_probs[idx]
                    mini_advantage = Ak[idx]
                    mini_retn = batch_retn[idx]

                    #evaluate current policy
                    V, curr_log_probs, entropy = self.evaluate(mini_obs, mini_acts)

                    #Probability ratio between new and old policy
                    logratios = curr_log_probs - mini_log_prob
                    ratios = torch.exp(logratios)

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
                    actor_loss.backward(retain_graph=True)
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
            #progress
            self._log_summary()

            #save checkpoint every 500k steps
            if timesN % 500000 == 0 and timesN > 0:
                self.save(f"ckpts/dkc_ppo_{timesN}.pth")
        self.writer.close()

    #methods for convenience, not too important
    def _log_summary(self):
        """Print training summary"""
        delta_t = self.logger['timesteps']
        i_so_far = self.logger['iterations']
        avg_ep_lens = np.mean(self.logger['batch_lens'])
        avg_ep_rews = np.mean([np.sum(ep_rews) for ep_rews in self.logger['batch_rews']])

        print(f"\n{'='*60}")
        print(f"Iteration {i_so_far}")
        print(f"{'='*60}")
        print(f"Average Episodic Length: {avg_ep_lens:.2f}")
        print(f"Average Episodic Return: {avg_ep_rews:.2f}")
        print(f"Timesteps So Far: {delta_t:,}")
        print(f"{'='*60}\n")

        #IMPORTANT: to save logs in tenserflow
        self.writer.add_scalar('Train/avg_episode_reward', avg_ep_rews, delta_t)
        self.writer.add_scalar('Train/avg_episode_length', avg_ep_lens, delta_t)
        self.writer.add_scalar('Train/iterations', i_so_far, delta_t)

    def save(self, filepath):
        """Save model checkpoint"""
        torch.save({
            'actor_state_dict': self.actor.state_dict(),
            'critic_state_dict': self.critic.state_dict(),
            'actor_optim_state_dict': self.actor_optim.state_dict(),
            'critic_optim_state_dict': self.critic_optim.state_dict(),
        }, filepath)
        print(f"✓ Model saved to {filepath}")

    def load(self, filepath):
        """Load model checkpoint"""
        checkpoint = torch.load(filepath, weights_only=False)
        self.actor.load_state_dict(checkpoint['actor_state_dict'])
        self.critic.load_state_dict(checkpoint['critic_state_dict'])
        self.actor_optim.load_state_dict(checkpoint['actor_optim_state_dict'])
        self.critic_optim.load_state_dict(checkpoint['critic_optim_state_dict'])
        print(f"✓ Model loaded from {filepath}")
