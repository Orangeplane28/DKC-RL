#!/usr/bin/env python3
"""
Hyperparameter tuning for Custom PPO using Ray Tune
"""
import ray
import os
from ray import tune
from ray.tune import Tuner, TuneConfig
from ray.tune.search.optuna import OptunaSearch
from ray.tune.schedulers import ASHAScheduler
from experiment import load_config, seed_all
from makeenviornment import make_vec_env
from myPPO import PPO
import json

TRIAL_STEPS = 100000

def train_tune(config):
    """Training function for Ray Tune"""
    cfg = load_config()
    env = make_vec_env(cfg)
    seed_all(cfg["seed"], env)
    agent = PPO(env, cfg["env"]["frame_skip"], **{**cfg["ppo"], **config})

    def report(agent):
        if not agent.logger['batch_lens']: #no episode finished in this batch
            return
        avg_ep_rews = sum(agent.logger['batch_rets']) / len(agent.logger['batch_rets'])
        avg_ep_lens = sum(agent.logger['batch_lens']) / len(agent.logger['batch_lens'])
        
        #Report metrics to Ray Tune - newer API uses dict
        tune.report({
            "timesteps": int(agent.logger['timesteps']),
            "episode_reward_mean": avg_ep_rews,
            "episode_length_mean": avg_ep_lens
        })

    #one learn() call, so the LR schedule spans the whole trial
    agent.learn(TRIAL_STEPS, run_dir=".", callback=report)
    env.close()

def theTuning():
    print("Ray Tune initializing...")
    ray.init(ignore_reinit_error=True, num_gpus=0)
    os.environ["CUDA_VISIBLE_DEVICES"] = ""  #Hide GPUs from Ray
    
    rollout_steps = load_config()["ppo"]["timesteps_per_batch"]
    #Hyperparameter search space
    config = {
        "lr": tune.loguniform(1e-5, 1e-3),
        "gamma": tune.uniform(0.95, 0.999),
        "clip": tune.uniform(0.1, 0.3),
        "lam": tune.uniform(0.9, 0.99),
        "ent_coef": tune.loguniform(0.001, 0.1),
        "n_updates_per_iteration": tune.choice([4, 8, 10]),
        "num_minibatches": tune.choice([rollout_steps // batch_size for batch_size in (512, 1024, 2048)])
    }
    
    #smart tune
    search_alg = OptunaSearch(metric="episode_reward_mean", mode="max")
    
    #Early-stopping scheduler (ASHA is the modern version)
    scheduler = ASHAScheduler(
        metric="episode_reward_mean",
        mode="max",
        time_attr="timesteps",
        max_t=TRIAL_STEPS,
        grace_period=10000,
        reduction_factor=2
    )
    
    #Run TUNE using modern Tuner API
    tuner = Tuner(
	tune.with_resources(train_tune, {"cpu": 4, "gpu": 0}),
        param_space=config,
        tune_config=TuneConfig(
            max_concurrent_trials=2,
            num_samples=20,  # N trials
            search_alg=search_alg,
            scheduler=scheduler,
        ),
        run_config=tune.RunConfig(
            name="dkc_tune",
        )
    )
    
    results = tuner.fit()
    
    # Get best result
    best_result = results.get_best_result(metric="episode_reward_mean", mode="max")
    
    #check if has best result
    if best_result is None:
        print("ERROR: No successful trials")
        ray.shutdown()
        return
    
    best_config = best_result.config
    
    print("\nThe Parameters Are Tuned:")
    for param, value in best_config.items():
        print(f"  {param:20s}: {value}")
    
    #same layout as config.json, copy it over to train with it
    cfg = load_config()
    cfg["ppo"].update(best_config)
    with open("config_tuned.json", 'w') as f:
        json.dump(cfg, f, indent=2)
    print("\nConfig Saved: config_tuned.json")
    print(f"Best reward: {best_result.metrics['episode_reward_mean']:.2f}")
    
    ray.shutdown()

if __name__ == "__main__":
    theTuning()
