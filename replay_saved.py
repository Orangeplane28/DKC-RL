#!/usr/bin/env python3
"""
Replay a saved episode with full controls
"""
import pickle
import sys
import os
import pygame
import numpy as np

def replay_episode(episode_data):
    """Replay recorded episode with full controls and stats"""
    print("="*70)
    print("  REPLAYING SAVED EPISODE")
    print("="*70)
    print(f"\nReward: {episode_data['total_reward']:+.1f}")
    print(f"Length: {episode_data['length']} steps")
    print(f"Score:  {episode_data['max_score']}")
    print(f"Lives:  {episode_data['final_lives']}")
    print(f"\nControls:")
    print("  SPACE: Pause/Resume")
    print("  ←/→:   Frame by frame (when paused)")
    print("  ↑/↓:   Speed up/slow down")
    print("  R:     Restart from beginning")
    print("  ESC:   Quit\n")
    
    pygame.init()
    
    # Large window
    display_width = 1024
    display_height = 768
    screen = pygame.display.set_mode((display_width, display_height + 140))
    pygame.display.set_caption(f"Saved Episode - Reward: {episode_data['total_reward']:+.1f}")
    clock = pygame.time.Clock()
    
    font_title = pygame.font.Font(None, 44)
    font_stats = pygame.font.Font(None, 36)
    font_small = pygame.font.Font(None, 26)
    font_tiny = pygame.font.Font(None, 22)
    
    frame_idx = 0
    paused = False
    running = True
    playback_speed = 60
    
    cumulative_reward = 0
    
    # Action names
    action_names = ["NOOP", "RIGHT", "LEFT", "JUMP", "RIGHT+JUMP", "RUN", "RIGHT+RUN"]
    
    while running:
        # Handle events
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key == pygame.K_SPACE:
                    paused = not paused
                elif event.key == pygame.K_r:
                    frame_idx = 0
                    cumulative_reward = 0
                    paused = False
                elif event.key == pygame.K_RIGHT and paused:
                    if frame_idx < len(episode_data['frames']) - 1:
                        frame_idx += 1
                        cumulative_reward = sum(episode_data['rewards'][:frame_idx])
                elif event.key == pygame.K_LEFT and paused:
                    if frame_idx > 0:
                        frame_idx -= 1
                        cumulative_reward = sum(episode_data['rewards'][:frame_idx])
                elif event.key == pygame.K_UP:
                    playback_speed = min(playback_speed + 10, 120)
                elif event.key == pygame.K_DOWN:
                    playback_speed = max(playback_speed - 10, 10)
        
        # Check if episode ended
        if frame_idx >= len(episode_data['frames']):
            screen.fill((20, 25, 40))
            
            # End screen
            end_title = font_title.render("EPISODE COMPLETE", True, (100, 255, 100))
            screen.blit(end_title, (display_width // 2 - 200, display_height // 2 - 100))
            
            stats_display = [
                f"Final Reward: {episode_data['total_reward']:+.2f}",
                f"Total Steps: {episode_data['length']}",
                f"Final Score: {episode_data['max_score']}",
                f"Lives Remaining: {episode_data['final_lives']}"
            ]
            
            y_offset = display_height // 2
            for stat in stats_display:
                text = font_stats.render(stat, True, (255, 255, 100))
                screen.blit(text, (display_width // 2 - 200, y_offset))
                y_offset += 50
            
            restart_text = font_small.render("Press R to restart or ESC to quit", True, (200, 200, 200))
            screen.blit(restart_text, (display_width // 2 - 200, y_offset + 50))
            
            pygame.display.flip()
            clock.tick(30)
            continue
        
        # Get current frame data
        frame = episode_data['frames'][frame_idx]
        info = episode_data['infos'][frame_idx]
        reward = episode_data['rewards'][frame_idx]
        action = episode_data['actions'][frame_idx]
        action_name = action_names[action] if action < len(action_names) else str(action)
        
        # Convert frame to pygame surface
        frame_surface = pygame.surfarray.make_surface(frame.swapaxes(0, 1))
        frame_scaled = pygame.transform.scale(frame_surface, (display_width, display_height))
        
        # Draw frame
        screen.fill((0, 0, 0))
        screen.blit(frame_scaled, (0, 0))
        
        # Stats overlay
        stats_y = display_height
        pygame.draw.rect(screen, (0, 0, 0), (0, stats_y, display_width, 140))
        
        # Progress bar
        progress = frame_idx / len(episode_data['frames'])
        bar_width = display_width - 40
        bar_height = 20
        pygame.draw.rect(screen, (40, 40, 40), (20, stats_y + 10, bar_width, bar_height))
        pygame.draw.rect(screen, (0, 220, 255), (20, stats_y + 10, int(bar_width * progress), bar_height))
        
        # Progress text on bar
        progress_text = font_tiny.render(f"{frame_idx:,} / {len(episode_data['frames']):,}", True, (255, 255, 255))
        screen.blit(progress_text, (display_width // 2 - 50, stats_y + 13))
        
        # Main stats (row 1)
        y1 = stats_y + 45
        stats1 = [
            (f"Reward: {cumulative_reward:+.1f}", (255, 255, 0)),
            (f"Score: {info.get('score', 0)}", (255, 255, 0)),
            (f"Lives: {info.get('lives', '?')}", (255, 255, 0)),
            (f"Action: {action_name}", (0, 255, 255)),
        ]
        
        x_offset = 30
        for text, color in stats1:
            rendered = font_stats.render(text, True, color)
            screen.blit(rendered, (x_offset, y1))
            x_offset += 250
        
        # Controls (row 2)
        y2 = stats_y + 90
        controls = "SPACE:Pause | ←→:Frame | ↑↓:Speed | R:Restart | ESC:Quit"
        control_text = font_small.render(controls, True, (180, 180, 180))
        screen.blit(control_text, (30, y2))
        
        # Speed indicator
        speed_text = font_small.render(f"{playback_speed} FPS", True, (150, 255, 150))
        screen.blit(speed_text, (display_width - 130, y2))
        
        # Paused indicator overlay
        if paused:
            pause_bg = pygame.Surface((250, 80))
            pause_bg.set_alpha(220)
            pause_bg.fill((0, 0, 0))
            screen.blit(pause_bg, (display_width // 2 - 125, 30))
            
            pause_text = font_title.render("PAUSED", True, (255, 50, 50))
            screen.blit(pause_text, (display_width // 2 - 90, 45))
        
        pygame.display.flip()
        
        # Advance frame
        if not paused:
            cumulative_reward += reward
            frame_idx += 1
        
        clock.tick(playback_speed if not paused else 30)
    
    print("\n✓ Replay finished!")
    pygame.quit()

def main():
    if len(sys.argv) < 2:
        print("Usage: python replay_saved.py <episode_file.pkl>")
        print("\nAvailable saved episodes:")
        if os.path.exists('saved_episodes'):
            for f in sorted(os.listdir('saved_episodes')):
                if f.endswith('.pkl'):
                    filepath = f'saved_episodes/{f}'
                    try:
                        with open(filepath, 'rb') as file:
                            ep = pickle.load(file)
                            print(f"  - {f}")
                            print(f"      Reward: {ep['total_reward']:+.2f}, Steps: {ep['length']}, Score: {ep['max_score']}")
                    except:
                        print(f"  - {f} (error loading)")
        else:
            print("  No saved_episodes directory found")
        return
    
    episode_file = sys.argv[1]
    
    if not os.path.exists(episode_file):
        print(f"❌ File not found: {episode_file}")
        return
    
    print(f"Loading: {episode_file}")
    with open(episode_file, 'rb') as f:
        episode_data = pickle.load(f)
    
    print(f"✓ Loaded episode:")
    print(f"  Reward: {episode_data['total_reward']:+.2f}")
    print(f"  Steps:  {episode_data['length']}")
    print(f"  Score:  {episode_data['max_score']}")
    print(f"  Lives:  {episode_data.get('final_lives', '?')}")
    
    replay_episode(episode_data)

if __name__ == "__main__":
    main()
