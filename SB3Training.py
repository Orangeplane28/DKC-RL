#!/usr/bin/env python3
"""
Train Stable Baselines 3 PPO on DKC Level 1 (3M timesteps)
For fair comparison with Custom PPO
"""
import json
import os
from datetime import datetime
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback
from makeenviornment import make_dkc_env
import torch
import gymnasium as gym
import numpy as np

class SqueezeObservation(gym.ObservationWrapper):
    """Remove last dimension if it's 1 for SB3 compatibility"""
    def __init__(self, env):
        super().__init__(env)
        old_shape = env.observation_space.shape
        if old_shape[-1] == 1:
            new_shape = old_shape[:-1]
            self.observation_space = gym.spaces.Box(
                low=0, high=255,
                shape=new_shape,
                dtype=np.uint8
            )
    
    def observation(self, obs):
        if obs.shape[-1] == 1:
            return obs.squeeze(-1)
        return obs

def train_sb3_ppo():
    print("="*70)
    print("  STABLE BASELINES 3 PPO - Level 1 Training")
    print("="*70)
    
    # Load same hyperparameters for fair comparison
#    print("\n[1/3] Loading optimized hyperparameters...")
 #   with open('best_hyperparameters.json', 'r') as f:
  #      custom_config = json.load(f)
    
    sb3_config = {
    'policy': 'CnnPolicy',
    'learning_rate': 3e-4,
    'n_steps': 2048,
    'batch_size': 64,
    'n_epochs': 10,
    'gamma': 0.99,
    'gae_lambda': 0.95,
    'clip_range': 0.2,
    'ent_coef': 0.0,
    'verbose': 1,
    'tensorboard_log': './sb3_logs/'
    }
    print("✓ Config mapped to SB3 format:")
    for param, value in sb3_config.items():
        print(f"  - {param:15s}: {value}")
    
    # Check GPU
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"\n✓ Device: {device}")
    if torch.cuda.is_available():
        print(f"  GPU: {torch.cuda.get_device_name(0)}")
    
    # Create environment
    print("\n[2/3] Creating environment...")
    env = make_dkc_env()
    env = SqueezeObservation(env)
    print("✓ Environment ready (DKC Level 1)")
    
    # Create SB3 PPO agent
    print("\n[3/3] Creating SB3 PPO agent...")
    model = PPO(**sb3_config, env=env, device=device)
    
    print("✓ SB3 agent initialized")
    print(f"  - Using same hyperparameters as Custom PPO")
    print(f"  - Architecture: CnnPolicy (Nature DQN)")
    
    # Create directories
    os.makedirs("comparison_models", exist_ok=True)
    os.makedirs("comparison_models/sb3_checkpoints", exist_ok=True)
    os.makedirs("sb3_logs", exist_ok=True)
    
    # Checkpoint callback (save every 500k steps)
    checkpoint_callback = CheckpointCallback(
        save_freq=500_000,
        save_path='./comparison_models/sb3_checkpoints/',
        name_prefix='sb3_ppo_level1'
    )
    
    # Train
    print("\n" + "="*70)
    print("  STARTING SB3 PPO TRAINING")
    print("="*70)
    print("  - Timesteps: 3,000,000")
    print("  - Expected time: 1-2 days")
    print("  - Checkpoints: Every 500k steps → comparison_models/sb3_checkpoints/")
    print("  - TensorBoard: tensorboard --logdir=./sb3_logs/")
    print("="*70 + "\n")
    
    training_completed = False
    
    try:
        # Train for 3 million timesteps
        model.learn(
            total_timesteps=3_000_000,
            callback=checkpoint_callback,
            progress_bar=True
        )
        training_completed = True
        
    except KeyboardInterrupt:
        print("\n\n⚠ Training interrupted by user!")
        
    except Exception as e:
        print(f"\n\n❌ Error during training: {e}")
        import traceback
        traceback.print_exc()
        
    finally:
        # ALWAYS save model (even if interrupted)
        print("\n" + "="*70)
        print("  SAVING MODEL")
        print("="*70)
        
        try:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            final_path = f"comparison_models/sb3_ppo_level1_{timestamp}"
            
            # Save timestamped version
            print(f"Saving timestamped model: {final_path}.zip")
            model.save(final_path)
            
            # Save final version
            print(f"Saving final model: comparison_models/sb3_ppo_level1_final.zip")
            model.save("comparison_models/sb3_ppo_level1_final")
            
            # Verify files exist
            timestamped_file = f"{final_path}.zip"
            final_file = "comparison_models/sb3_ppo_level1_final.zip"
            
            if os.path.exists(timestamped_file):
                size = os.path.getsize(timestamped_file) / (1024*1024)
                print(f"✓ Timestamped file created: {size:.2f} MB")
            else:
                print(f"❌ WARNING: Timestamped file not found!")
            
            if os.path.exists(final_file):
                size = os.path.getsize(final_file) / (1024*1024)
                print(f"✓ Final file created: {size:.2f} MB")
            else:
                print(f"❌ WARNING: Final file not found!")
            
            print(f"\n✓ Model trained for: {model.num_timesteps:,} timesteps")
            
            if training_completed:
                print("\n" + "="*70)
                print("  SB3 PPO TRAINING COMPLETE ✓")
                print("="*70)
            else:
                print("\n" + "="*70)
                print("  TRAINING STOPPED - MODEL SAVED")
                print("="*70)
                
        except Exception as e:
            print(f"❌ Error saving model: {e}")
            import traceback
            traceback.print_exc()
        
        finally:
            env.close()
            print("\n✓ Environment closed")

if __name__ == "__main__":
    train_sb3_ppo()
