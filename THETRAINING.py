#!/usr/bin/env python3

import json
import os
from datetime import datetime
from makeenviornment import make_dkc_env
from myPPO import PPO
import torch
import traceback #traceback is useful for e.message

def train_custom_ppo():
    print("="*100)
    print("  CUSTOM PPO")
    print("="*100)

    #best hyperparameters according to Ray Tune
    with open('best_hyperparameters.json', 'r') as f:
       best_config = json.load(f)

    #GPU
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if torch.cuda.is_available():
        print(f"  GPU: {torch.cuda.get_device_name(0)}")

    #DKC environment and agent
    env = make_dkc_env()
    agent = PPO(env, **best_config)

    #will compare later
    os.makedirs("comparison_models", exist_ok=True)
    
    #Train the GOAT
    print("\n" + "="*100)
    print("  STARTING CUSTOM PPO TRAINING")
    print("  - Level: Only First Level")
    print("  - Timesteps: 10,000,000")
    print("  - Checkpoints: Every 100k steps -> comparison_models/")
    print("="*100 + "\n")
    
    try:
        agent.learn(totalTimesteps=10000000)

        # Save final model
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        final_path = f"comparison_models/custom_ppo_level1_{timestamp}.pth"
        agent.save(final_path)
        agent.save("comparison_models/custom_ppo_final.pth")
        
        print("\n" + "="*100)
        print("  CUSTOM PPO TRAINING COMPLETE")
        print("="*100)
        print(f"Model saved:")
        print(f"  - {final_path}")
        print(f"  - comparison_models/custom_ppo_final.pth")
        print("="*70)
        
    except KeyboardInterrupt:
        agent.save("comparison_models/custom_ppo_level1_interrupted.pth")
        
    except Exception as e:
        print(f"Error during training: {e}")
        traceback.print_exc() #useful traceback

    finally:
        env.close()
        print("ALL IS DONE")

if __name__ == "__main__":
    train_custom_ppo()
