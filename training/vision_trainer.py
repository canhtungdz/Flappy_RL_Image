import os
import sys
import gc
import numpy as np
from typing import Tuple

# Add root to path
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.append(ROOT_DIR)

from agent.dqn_agent import VisionDQNAgent
from game_env.flappy_env import FlappyBirdEnv
from .vision_config import VisionDQNConfig


class VisionDQNTrainer:
    """
    Trainer class để train Vision DQN agent với Flappy Bird.
    
    Sử dụng FlappyBirdEnv (Gym-style) thay vì gọi trực tiếp game.
    Agent nhận frame ảnh thay vì tọa độ.
    
    Tối ưu memory: tái sử dụng 1 env instance cho tất cả episodes.
    """
    
    def __init__(self, config: VisionDQNConfig, resume_from: str = None):
        self.config = config
        self.agent = VisionDQNAgent(
            num_frames=config.num_frames,
            action_dim=config.action_dim,
            hidden_dim=config.hidden_dim,
            lr=config.lr,
            gamma=config.gamma,
            epsilon_start=config.epsilon_start,
            epsilon_end=config.epsilon_end,
            epsilon_decay=config.epsilon_decay,
            buffer_size=config.buffer_size,
            batch_size=config.batch_size,
            target_update_freq=config.target_update_freq
        )
        
        # Tạo 1 env instance duy nhất — tái sử dụng cho tất cả episodes
        self.env = FlappyBirdEnv(
            render=False,
            frame_size=config.frame_size,
            reward_alive=config.reward_alive,
            reward_pass_pipe=config.reward_pass_pipe,
            reward_death=config.reward_death
        )
        
        # Create directories
        os.makedirs(config.checkpoint_dir, exist_ok=True)
        os.makedirs(config.log_dir, exist_ok=True)
        
        # Stats với giới hạn để tránh memory leak
        self.episode_rewards = []
        self.episode_scores = []
        self.episode_steps = []
        self.best_score = 0
        self.start_episode = 0
        self.max_history = 10000
        
        # Resume from checkpoint if provided
        if resume_from and os.path.exists(resume_from):
            self.load_checkpoint(resume_from)
    
    def load_checkpoint(self, checkpoint_path: str):
        """Load checkpoint để tiếp tục training."""
        print(f"Loading checkpoint from {checkpoint_path}...")
        
        # Load agent
        self.agent.load(checkpoint_path)
        
        # Try to load training stats
        stats_path = checkpoint_path.replace('.pth', '_stats.pth')
        if os.path.exists(stats_path):
            import torch
            stats = torch.load(stats_path, weights_only=False)
            
            self.episode_rewards = stats.get('episode_rewards', [])[-self.max_history:]
            self.episode_scores = stats.get('episode_scores', [])[-self.max_history:]
            self.episode_steps = stats.get('episode_steps', [])[-self.max_history:]
            self.best_score = stats.get('best_score', 0)
            self.start_episode = stats.get('episode', 0)
            print(f"✓ Resumed from episode {self.start_episode}")
            print(f"✓ Best score so far: {self.best_score}")
        else:
            print("⚠ Training stats not found. Starting with fresh stats.")
    
    def save_checkpoint(self, episode: int, checkpoint_path: str):
        """Save checkpoint cùng với training stats."""
        # Save agent
        self.agent.save(checkpoint_path)
        
        # Save training stats
        import torch
        stats_path = checkpoint_path.replace('.pth', '_stats.pth')
        torch.save({
            'episode': episode + 1,
            'episode_rewards': self.episode_rewards[-self.max_history:],
            'episode_scores': self.episode_scores[-self.max_history:],
            'episode_steps': self.episode_steps[-self.max_history:],
            'best_score': self.best_score
        }, stats_path)
    
    def train_episode(self) -> Tuple[float, int, int]:
        """
        Train một episode (tái sử dụng self.env).
        
        Returns:
            (total_reward, score, steps)
        """
        # Reset environment và agent
        frame = self.env.reset()
        self.agent.reset(frame)
        
        total_reward = 0
        steps = 0
        
        while steps < self.config.max_steps_per_episode:
            # Select action (cũng tự push frame vào stacker)
            action = self.agent.select_action(frame, training=True)
            
            # Lấy state TRƯỚC khi step (đã được push trong select_action)
            current_state = self.agent.get_current_state()
            
            # Execute action trong environment
            next_frame, reward, done = self.env.step(action)
            
            # Push next_frame để có next_state
            next_state = self.agent.frame_stacker.push(next_frame)
            
            # Store transition (uint8 states)
            self.agent.store_transition(
                current_state, action, reward, next_state, done
            )
            
            # Train agent mỗi train_freq steps
            if steps % self.config.train_freq == 0:
                self.agent.train_step()
            
            # Update
            frame = next_frame
            total_reward += reward
            steps += 1
            
            if done:
                break
        
        return total_reward, self.env.get_score(), steps
    
    def train(self):
        """Main training loop."""
        print("=" * 60)
        if self.start_episode > 0:
            print(f"Resuming Vision DQN Training from Episode {self.start_episode}")
        else:
            print("Starting Vision DQN Training")
        print("=" * 60)
        print(f"Device: {self.agent.device}")
        print(f"Total episodes: {self.config.num_episodes}")
        print(f"Frame size: {self.config.frame_size}")
        print(f"Stacked frames: {self.config.num_frames}")
        print(f"Buffer size: {self.config.buffer_size}")
        print(f"Best score: {self.best_score}")
        print()
        
        for episode in range(self.start_episode, self.config.num_episodes):
            # Train one episode
            total_reward, score, steps = self.train_episode()
            
            self.episode_rewards.append(total_reward)
            self.episode_scores.append(score)
            self.episode_steps.append(steps)
            
            # Giới hạn history
            if len(self.episode_rewards) > self.max_history:
                self.episode_rewards.pop(0)
                self.episode_scores.pop(0)
                self.episode_steps.pop(0)
            
            # Periodic garbage collection (mỗi 100 episodes)
            if (episode + 1) % 100 == 0:
                gc.collect()
            
            # Logging
            if (episode + 1) % self.config.log_freq == 0:
                self._log_progress(episode)
            
            # Save checkpoint
            if (episode + 1) % self.config.save_freq == 0:
                checkpoint_path = os.path.join(
                    self.config.checkpoint_dir,
                    f"vision_dqn_ep_{episode + 1}.pth"
                )
                self.save_checkpoint(episode, checkpoint_path)
            
            # Save best model
            if score > self.best_score:
                self.best_score = score
                best_path = os.path.join(self.config.checkpoint_dir, "vision_best.pth")
                self.save_checkpoint(episode, best_path)
        
        # Final save
        final_path = os.path.join(self.config.checkpoint_dir, "vision_final.pth")
        self.save_checkpoint(self.config.num_episodes - 1, final_path)
        
        # Cleanup
        self.env.close()
        
        print("=" * 60)
        print("Vision DQN Training completed!")
        print(f"Best score: {self.best_score}")
        print("=" * 60)
    
    def _log_progress(self, episode: int):
        """Log training progress."""
        n = self.config.log_freq
        avg_reward = np.mean(self.episode_rewards[-n:])
        avg_score = np.mean(self.episode_scores[-n:])
        avg_steps = np.mean(self.episode_steps[-n:])
        
        epsilon = self.agent.epsilon_end + (self.agent.epsilon_start - self.agent.epsilon_end) * \
                 np.exp(-1. * self.agent.steps_done / self.agent.epsilon_decay)
        
        # Memory usage (RAM)
        try:
            import psutil
            mem_mb = psutil.Process().memory_info().rss / 1024 / 1024
            mem_str = f"{mem_mb:.0f}MB"
        except ImportError:
            mem_str = "N/A (install psutil)"
        
        print(f"Episode {episode + 1}/{self.config.num_episodes}")
        print(f"  Avg Reward: {avg_reward:.2f}")
        print(f"  Avg Score:  {avg_score:.2f}")
        print(f"  Avg Steps:  {avg_steps:.0f}")
        print(f"  Epsilon:    {epsilon:.4f}")
        print(f"  Total Steps: {self.agent.steps_done}")
        print(f"  Buffer:     {len(self.agent.memory)}")
        if self.agent.loss_history:
            print(f"  Avg Loss:   {np.mean(self.agent.loss_history[-100:]):.6f}")
        print(f"  Best Score: {self.best_score}")
        print(f"  RAM Usage:  {mem_str}")
        print()
