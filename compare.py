#!/usr/bin/env python3
"""
Load both trained models and compare performance - FIXED VERSION
"""
import torch
import numpy as np
import os
from makeenviornment import make_dkc_env
from myPPO import PPO
from stable_baselines3 import PPO as SB3_PPO

def evaluate_custom_ppo(model_path, num_episodes=10):
    """Evaluate Custom PPO"""
    print("\n" + "="*70)
    print("  EVALUATING CUSTOM PPO")
    print("="*70)
    
    # Verify file exists
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model not found: {model_path}")
    
    file_size = os.path.getsize(model_path) / (1024*1024)
    mod_time = os.path.getmtime(model_path)
    print(f"Model file: {model_path}")
    print(f"  Size: {file_size:.2f} MB")
    print(f"  Modified: {os.path.getctime(model_path)}")
    
    env = make_dkc_env()
    agent = PPO(env)
    
    agent.load(model_path)
    agent.actor.eval()
    
    rewards = []
    lengths = []
    
    for ep in range(num_episodes):
        obs, _ = env.reset()
        done = False
        ep_reward = 0
        ep_length = 0
        
        while not done:
            with torch.no_grad():
                action, _ = agent.get_action(obs, deterministic=True)
            
            obs, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            ep_reward += reward
            ep_length += 1
        
        rewards.append(ep_reward)
        lengths.append(ep_length)
        print(f"  Episode {ep+1}: Reward={ep_reward:.2f}, Length={ep_length}")
    
    env.close()
    
    return {
        'mean_reward': np.mean(rewards),
        'std_reward': np.std(rewards),
        'mean_length': np.mean(lengths),
        'rewards': rewards
    }

def evaluate_sb3_ppo(model_path, num_episodes=10):
    """Evaluate SB3 PPO - FIXED"""
    print("\n" + "="*70)
    print("  EVALUATING SB3 PPO")
    print("="*70)
    
    # CRITICAL: Check if file exists WITHOUT .zip extension
    if not model_path.endswith('.zip'):
        check_path = model_path + '.zip'
    else:
        check_path = model_path
        model_path = model_path[:-4]  # Remove .zip for loading
    
    if not os.path.exists(check_path):
        raise FileNotFoundError(f"Model not found: {check_path}")
    
    file_size = os.path.getsize(check_path) / (1024*1024)
    print(f"Model file: {check_path}")
    print(f"  Size: {file_size:.2f} MB")
    print(f"  Modified: {os.path.getctime(check_path)}")
    
    env = make_dkc_env()
    
    # Add squeeze wrapper for SB3
    import gymnasium as gym
    class SqueezeObservation(gym.ObservationWrapper):
        def __init__(self, env):
            super().__init__(env)
            old_shape = env.observation_space.shape
            if old_shape[-1] == 1:
                new_shape = old_shape[:-1]
                self.observation_space = gym.spaces.Box(
                    low=0, high=255, shape=new_shape, dtype=np.uint8
                )
        def observation(self, obs):
            return obs.squeeze(-1) if obs.shape[-1] == 1 else obs
    
    env = SqueezeObservation(env)
    
    print(f"Loading model...")
    model = SB3_PPO.load(model_path)
    
    # CRITICAL: Verify model was trained
    print(f"  Model trained for: {model.num_timesteps} timesteps")
    if model.num_timesteps < 1_000_000:
        print(f"  ⚠️  WARNING: Model only trained for {model.num_timesteps} steps!")
    
    rewards = []
    lengths = []
    
    for ep in range(num_episodes):
        obs, _ = env.reset()
        done = False
        ep_reward = 0
        ep_length = 0
        
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            ep_reward += reward
            ep_length += 1
        
        rewards.append(ep_reward)
        lengths.append(ep_length)
        print(f"  Episode {ep+1}: Reward={ep_reward:.2f}, Length={ep_length}")
    
    env.close()
    
    return {
        'mean_reward': np.mean(rewards),
        'std_reward': np.std(rewards),
        'mean_length': np.mean(lengths),
        'rewards': rewards,
        'num_timesteps': model.num_timesteps
    }

def compare_models(custom_path, sb3_path, num_episodes=10):
    """Compare both models"""
    
    print("="*70)
    print("  MODEL COMPARISON - Custom PPO vs SB3")
    print("="*70)
    
    # Evaluate both
    custom_results = evaluate_custom_ppo(custom_path, num_episodes)
    sb3_results = evaluate_sb3_ppo(sb3_path, num_episodes)
    
    # Print comparison
    print("\n" + "="*70)
    print("  FINAL COMPARISON")
    print("="*70)
    
    print(f"\nCustom PPO:")
    print(f"  Mean Reward:  {custom_results['mean_reward']:.2f} ± {custom_results['std_reward']:.2f}")
    print(f"  Mean Length:  {custom_results['mean_length']:.1f}")
    
    print(f"\nSB3 PPO:")
    print(f"  Mean Reward:  {sb3_results['mean_reward']:.2f} ± {sb3_results['std_reward']:.2f}")
    print(f"  Mean Length:  {sb3_results['mean_length']:.1f}")
    print(f"  Timesteps Trained: {sb3_results['num_timesteps']:,}")
    
    # Winner
    diff = custom_results['mean_reward'] - sb3_results['mean_reward']
    print(f"\nDifference: {diff:+.2f}")
    
    if abs(diff) < max(custom_results['std_reward'], sb3_results['std_reward']):
        print("✓ Performance is statistically similar")
        winner = "TIE"
    elif diff > 0:
        print("✓ Custom PPO WINS!")
        winner = "Custom PPO"
    else:
        print("✓ SB3 PPO WINS!")
        winner = "SB3 PPO"
    
    print("="*70)
    
    return {
        'custom': custom_results,
        'sb3': sb3_results,
        'winner': winner,
        'difference': diff
    }

if __name__ == "__main__":
    # CRITICAL: Find the NEWEST SB3 model
    import glob
    from datetime import datetime
    
    print("Searching for models...")
    
    # Find all SB3 models
    sb3_models = glob.glob("comparison_models/sb3_ppo_level1_*.zip")
    
    if not sb3_models:
        print("❌ No SB3 models found!")
        exit(1)
    
    # Sort by modification time (newest first)
    sb3_models.sort(key=os.path.getmtime, reverse=True)
    
    print(f"\nFound {len(sb3_models)} SB3 model(s):")
    for i, model in enumerate(sb3_models[:5]):  # Show top 5
        size = os.path.getsize(model) / (1024*1024)
        mtime = datetime.fromtimestamp(os.path.getmtime(model))
        print(f"  {i+1}. {model}")
        print(f"     Size: {size:.2f} MB, Modified: {mtime}")
    
    # Use the NEWEST model
    sb3_model = sb3_models[0][:-4]  # Remove .zip
    print(f"\n✓ Using newest model: {sb3_model}")
    
    custom_model = "comparison_models/custom_ppo_final.pth"
    
    # Verify custom model exists
    if not os.path.exists(custom_model):
        print(f"❌ Custom model not found: {custom_model}")
        exit(1)
    
    # Run comparison
    results = compare_models(custom_model, sb3_model, num_episodes=20)
    
    # Save results
    import json
    with open('comparison_results.json', 'w') as f:
        json.dump({
            'custom_mean': results['custom']['mean_reward'],
            'custom_std': results['custom']['std_reward'],
            'sb3_mean': results['sb3']['mean_reward'],
            'sb3_std': results['sb3']['std_reward'],
            'sb3_timesteps': results['sb3']['num_timesteps'],
            'winner': results['winner'],
            'difference': results['difference']
        }, f, indent=2)
    
    print("\n✓ Results saved to comparison_results.json")
