#!/usr/bin/env python3
"""
Debug recording.py to see what's happening
"""
import os

print("="*70)
print("  CHECKING ENVIRONMENT")
print("="*70)

# 1. Check for checkpoints
print("\n1. Looking for checkpoints...")
checkpoints = []

if os.path.exists('ckpts'):
    ckpt_files = [f for f in os.listdir('ckpts') if f.endswith('.pth')]
    print(f"   Found {len(ckpt_files)} in ckpts/:")
    for f in ckpt_files:
        print(f"     - {f}")
        checkpoints.append(os.path.join('ckpts', f))
else:
    print("   ✗ ckpts/ directory not found")

if os.path.exists('comparison_models/custom_ppo_final.pth'):
    print(f"   ✓ Found comparison_models/custom_ppo_final.pth")
    checkpoints.append('comparison_models/custom_ppo_final.pth')
else:
    print("   ✗ comparison_models/custom_ppo_final.pth not found")

print(f"\n   Total checkpoints: {len(checkpoints)}")

# 2. Test environment creation
print("\n2. Testing environment creation...")
try:
    from makeenviornment import make_dkc_env
    env = make_dkc_env()
    print(f"   ✓ Environment created")
    print(f"   - Observation space: {env.observation_space}")
    print(f"   - Action space: {env.action_space}")
    print(f"   - Number of actions: {env.action_space.n}")
    env.close()
    print(f"   ✓ Environment closed")
except Exception as e:
    print(f"   ✗ Error: {e}")
    import traceback
    traceback.print_exc()

# 3. Test agent loading
if checkpoints:
    print(f"\n3. Testing agent loading with first checkpoint...")
    try:
        from makeenviornment import make_dkc_env
        from myPPO import PPO
        import torch
        
        test_ckpt = checkpoints[0]
        print(f"   Testing: {os.path.basename(test_ckpt)}")
        
        env = make_dkc_env()
        agent = PPO(env)
        print(f"   ✓ Agent created")
        print(f"   - Expected action dim: {agent.act_dim}")
        
        agent.load(test_ckpt)
        print(f"   ✓ Checkpoint loaded successfully!")
        
        agent.actor.eval()
        print(f"   ✓ Actor set to eval mode")
        
        # Try one step
        obs, _ = env.reset()
        print(f"   ✓ Environment reset")
        print(f"   - Observation shape: {obs.shape}")
        
        with torch.no_grad():
            action, _ = agent.get_action(obs)
        print(f"   ✓ Got action: {action}")
        
        env.close()
        print(f"   ✓ All tests passed!")
        
    except Exception as e:
        print(f"   ✗ Error: {e}")
        import traceback
        traceback.print_exc()
else:
    print("\n3. ✗ No checkpoints to test")

print("\n" + "="*70)
print("  DIAGNOSIS COMPLETE")
print("="*70)
