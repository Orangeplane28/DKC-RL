#!/usr/bin/env python3
"""
Check what Gymnasium/Retro already provides in info dict
"""
import retro

print("="*70)
print("  CHECKING GYM-RETRO INFO DICT")
print("="*70)

# Create environment WITHOUT rendering
env = retro.make('DonkeyKongCountry-Snes', render_mode=None)
obs, info = env.reset()

print("\n[1] Available keys in info dict after reset:")
print("-" * 70)
if len(info) == 0:
    print("  (Empty - no keys available)")
else:
    for key in sorted(info.keys()):
        value = info[key]
        print(f"  {key:20s} = {value} (type: {type(value).__name__})")

print("\n[2] Taking 1000 random steps to collect all info keys...")
print("-" * 70)

# Collect ALL keys that appear during gameplay
all_keys = set()
samples = []

for i in range(1000):
    action = env.action_space.sample()
    obs, reward, terminated, truncated, info = env.step(action)
    
    # Track all keys
    all_keys.update(info.keys())
    samples.append(dict(info))  # Store copy
    
    if terminated or truncated:
        obs, info = env.reset()

print(f"Found {len(all_keys)} unique info keys total")

if len(all_keys) == 0:
    print("\n⚠️  WARNING: No info keys available!")
    print("Retro environment is not configured with data.json")
else:
    print("\n[3] All info keys found:")
    print("-" * 70)
    for key in sorted(all_keys):
        # Get all values for this key
        values = [s.get(key, None) for s in samples if key in s]
        if values:
            unique = set(values)
            if len(unique) > 1:
                print(f"  {key:20s}: {min(values)} → {max(values)} ✓ (changes)")
            else:
                print(f"  {key:20s}: {values[0]} (constant)")

env.close()

print("\n" + "="*70)
print("  RESULT")
print("="*70)

if len(all_keys) == 0:
    print("\n❌ No info variables available!")
    print("\nThis means Retro is NOT configured for DKC.")
    print("You'll need to use RAM search or accept simple rewards.")
else:
    print(f"\n✓ Found {len(all_keys)} variables")
    print("\nUseful for rewards:")
    for key in sorted(all_keys):
        if any(word in key.lower() for word in ['score', 'x', 'y', 'lives', 'pos', 'banana', 'coin', 'health']):
            print(f"  • {key}")
