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
from makeenviornment import make_dkc_env
from myPPO import PPO
import json

def train_tune(config):
    """Training function for Ray Tune"""
    env = make_dkc_env()
    agent = PPO(env, **config)
    
    #hyperparameter refinement:
    for i in range(10):  #10 iterations of training
        agent.learn(totalTimesteps=10000) #10k steps per iteration
        
        # Calculate metrics from logger
        avg_ep_rews = sum([sum(ep_rews) for ep_rews in agent.logger['batch_rews']]) / len(agent.logger['batch_rews'])
        avg_ep_lens = sum(agent.logger['batch_lens']) / len(agent.logger['batch_lens'])
        
        #Report metrics to Ray Tune - newer API uses dict
        tune.report({
            "episode_reward_mean": avg_ep_rews,
            "episode_length_mean": avg_ep_lens
        })
	
    
    env.close()

def theTuning():
    print("Ray Tune initializing...")
    ray.init(ignore_reinit_error=True, num_gpus=0)
    os.environ["CUDA_VISIBLE_DEVICES"] = ""  #Hide GPUs from Ray
    
    #Hyperparameter search space
    config = {
        "lr": tune.loguniform(1e-5, 1e-3),
        "gamma": tune.uniform(0.95, 0.999),
        "clip": tune.uniform(0.1, 0.3),
        "lam": tune.uniform(0.9, 0.99),
        "ent_coef": tune.loguniform(0.001, 0.1),
        "n_updates_per_iteration": tune.choice([4, 8, 10]),
        "timesteps_per_batch": tune.choice([512, 1024, 2048])
    }
    
    #smart tune
    search_alg = OptunaSearch(metric="episode_reward_mean", mode="max")
    
    #Early-stopping scheduler (ASHA is the modern version)
    scheduler = ASHAScheduler(
        metric="episode_reward_mean",
        mode="max",
        max_t=10,  # 10 iterations per trial
        grace_period=1,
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
    
    #save best_config
    with open("best_hyperparameters.json", 'w') as f:
        json.dump(best_config, f, indent=2)
    print("\nHyperparameters Saved: best_hyperparameters.json")
    print(f"Best reward: {best_result.metrics['episode_reward_mean']:.2f}")
    
    ray.shutdown()

if __name__ == "__main__":
    theTuning()
