#!/usr/bin/env python3
"""
Record 5000 episodes and save the best ones
Usage:  python save.py [checkpoint.pth]   (default: newest runs/*/final.pth)
"""
import sys
from pathlib import Path
import torch
import pygame
import numpy as np
import os
import pickle
from datetime import datetime

def record_many_episodes(model_path, num_episodes=5000, save_top_n=10):
    """Record many episodes and save the top N best ones"""
    from makeenviornment import make_dkc_env
    from myPPO import PPO, action_count
    
    print("="*70)
    print("  RECORDING MANY EPISODES")
    print("="*70)
    print(f"\nModel: {os.path.basename(model_path)}")
    print(f"Recording {num_episodes} episodes...")
    print(f"Will save top {save_top_n} episodes\n")
    
    pygame.init()
    screen = pygame.display.set_mode((600, 450))
    pygame.display.set_caption("Recording Episodes...")
    clock = pygame.time.Clock()
    font_large = pygame.font.Font(None, 48)
    font_med = pygame.font.Font(None, 36)
    font_small = pygame.font.Font(None, 24)
    font_tiny = pygame.font.Font(None, 20)
    
    record_env = make_dkc_env(render_mode='rgb_array', n_actions=action_count(model_path))
    
    agent = PPO(record_env)
    agent.load(model_path)
    agent.actor.eval()
    print(f"✓ Model loaded\n")
    
    all_episodes = []
    best_reward = -float('inf')
    worst_best = -float('inf')  # Worst reward among top N
    
    for episode_num in range(num_episodes):
        if episode_num % 100 == 0:
            print(f"Episode {episode_num}/{num_episodes}... (Best so far: {best_reward:+.2f})")
        
        obs, info = record_env.reset()
        done = False
        
        episode_data = {
            'observations': [],
            'actions': [],
            'rewards': [],
            'infos': [],
            'frames': []
        }
        
        ep_reward = 0
        step = 0
        max_score = 0
        
        while not done:
            # Quick event handling (no detailed display for speed)
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    record_env.close()
                    pygame.quit()
                    return all_episodes
                if event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                    print("\n✗ Recording cancelled")
                    record_env.close()
                    pygame.quit()
                    return all_episodes
            
            with torch.no_grad():
                action, _ = agent.get_action(obs)
            
            base_env = record_env
            while hasattr(base_env, 'env'):
                base_env = base_env.env
            frame = base_env.render()
            
            episode_data['observations'].append(obs.copy() if isinstance(obs, np.ndarray) else obs)
            episode_data['actions'].append(action)
            episode_data['frames'].append(frame.copy())
            
            obs, reward, terminated, truncated, info = record_env.step(action)
            done = terminated or truncated
            ep_reward += reward
            step += 1
            
            episode_data['rewards'].append(reward)
            episode_data['infos'].append(dict(info))
            
            current_score = info.get('score', 0)
            if current_score > max_score:
                max_score = current_score
            
            # Simple progress display (update every 10 episodes)
            if episode_num % 10 == 0:
                screen.fill((25, 35, 55))
                
                title = font_large.render("RECORDING", True, (255, 120, 120))
                screen.blit(title, (180, 50))
                
                progress_pct = (episode_num / num_episodes) * 100
                progress_text = font_med.render(f"{episode_num}/{num_episodes} ({progress_pct:.1f}%)", True, (200, 200, 200))
                screen.blit(progress_text, (120, 120))
                
                best_text = font_small.render(f"Best Reward: {best_reward:+.2f}", True, (100, 255, 100))
                screen.blit(best_text, (180, 180))
                
                current_text = font_small.render(f"Current: {ep_reward:+.2f}", True, (255, 255, 100))
                screen.blit(current_text, (180, 220))
                
                top_n_text = font_tiny.render(f"Top {len(all_episodes)} episodes saved", True, (150, 150, 150))
                screen.blit(top_n_text, (180, 260))
                
                esc_text = font_tiny.render("ESC to cancel", True, (150, 150, 150))
                screen.blit(esc_text, (230, 400))
                
                pygame.display.flip()
            
            clock.tick(200)  # Very fast recording
        
        episode_data['total_reward'] = ep_reward
        episode_data['length'] = step
        episode_data['max_score'] = max_score
        episode_data['final_lives'] = info.get('lives', '?')
        episode_data['episode_num'] = episode_num
        
        # Keep track of best episodes
        if ep_reward > best_reward:
            best_reward = ep_reward
            print(f"  ✓ NEW BEST! Episode {episode_num}: Reward {ep_reward:+.2f}, Score {max_score}")
        
        # Add to list if it's in top N
        if len(all_episodes) < save_top_n:
            all_episodes.append(episode_data)
            all_episodes.sort(key=lambda x: x['total_reward'], reverse=True)
            worst_best = all_episodes[-1]['total_reward']
        elif ep_reward > worst_best:
            all_episodes.append(episode_data)
            all_episodes.sort(key=lambda x: x['total_reward'], reverse=True)
            all_episodes = all_episodes[:save_top_n]  # Keep only top N
            worst_best = all_episodes[-1]['total_reward']
            if episode_num % 100 == 0:
                print(f"  New top-{save_top_n} entry: {ep_reward:+.2f}")
    
    record_env.close()
    pygame.quit()
    
    print("\n" + "="*70)
    print(f"  RECORDING COMPLETE")
    print("="*70)
    print(f"Recorded {num_episodes} episodes")
    print(f"Top {len(all_episodes)} episodes:")
    for i, ep in enumerate(all_episodes, 1):
        print(f"  {i}. Episode {ep['episode_num']}: Reward {ep['total_reward']:+.2f}, Steps {ep['length']}, Score {ep['max_score']}")
    print("="*70 + "\n")
    
    return all_episodes

def main():
    checkpoint_path = sys.argv[1] if len(sys.argv) > 1 else max(Path("runs").glob("*/final.pth"), key=os.path.getmtime)
    
    print("="*70)
    print("  MASS EPISODE RECORDING")
    print("="*70)
    print(f"\nCheckpoint: {checkpoint_path}")
    print(f"Recording: 5000 episodes")
    print(f"Saving: Top 10 best episodes")
    print("\nThis will take a while (maybe 30-60 minutes)...")
    
    input("\nPress Enter to start (or Ctrl+C to cancel)...")
    
    # Record episodes
    start_time = datetime.now()
    best_episodes = record_many_episodes(checkpoint_path, num_episodes=5000, save_top_n=10)
    end_time = datetime.now()
    duration = (end_time - start_time).total_seconds()
    
    if not best_episodes:
        print("❌ Recording cancelled or failed")
        return
    
    # Save all top episodes
    os.makedirs('saved_episodes', exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    print(f"\nSaving top {len(best_episodes)} episodes...")
    for i, episode in enumerate(best_episodes, 1):
        save_path = f'saved_episodes/top{i:02d}_reward{episode["total_reward"]:+.0f}_{timestamp}.pkl'
        with open(save_path, 'wb') as f:
            pickle.dump(episode, f)
        print(f"  ✓ Saved #{i}: {save_path}")
    
    # Also save the absolute best one with a simple name
    best_path = 'saved_episodes/best_from_5000.pkl'
    with open(best_path, 'wb') as f:
        pickle.dump(best_episodes[0], f)
    print(f"\n  ✓ Best saved as: {best_path}")
    
    print(f"\n{'='*70}")
    print("  SUMMARY")
    print(f"{'='*70}")
    print(f"Total time: {duration/60:.1f} minutes")
    print(f"Episodes recorded: 5000")
    print(f"Best reward: {best_episodes[0]['total_reward']:+.2f}")
    print(f"Best score: {best_episodes[0]['max_score']}")
    print(f"\nTo replay best episode:")
    print(f"  python replay_saved.py {best_path}")
    print(f"{'='*70}\n")

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n✗ Interrupted by user")
    except Exception as e:
        print(f"\n\n✗ Error: {e}")
        import traceback
        traceback.print_exc()
