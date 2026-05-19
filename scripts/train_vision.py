#!/usr/bin/env python3
"""
Train Vision DQN Agent cho Flappy Bird.

Sử dụng CNN (Nature DQN 2015) để học chơi game từ pixel.
Hỗ trợ chạy trên cả local (macOS/Linux) và Google Colab.

Usage:
    # Train từ đầu
    python scripts/train_vision.py
    
    # Resume từ checkpoint
    python scripts/train_vision.py --resume checkpoints_vision/vision_dqn_ep_1000.pth
    
    # Tùy chỉnh hyperparameters
    python scripts/train_vision.py --episodes 5000 --lr 0.0001
"""
import os
import sys
import argparse

# Headless mode cho Colab / server
os.environ.setdefault('SDL_VIDEODRIVER', 'dummy')
os.environ.setdefault('SDL_AUDIODRIVER', 'dummy')

# Add root to path
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.append(ROOT_DIR)

from training.vision_config import VisionDQNConfig
from training.vision_trainer import VisionDQNTrainer


def parse_args():
    parser = argparse.ArgumentParser(description="Train Vision DQN for Flappy Bird")
    
    # Resume
    parser.add_argument('--resume', type=str, default=None,
                        help='Path to checkpoint to resume from')
    
    # Training
    parser.add_argument('--episodes', type=int, default=10000,
                        help='Number of episodes to train')
    parser.add_argument('--lr', type=float, default=0.00025,
                        help='Learning rate')
    parser.add_argument('--batch-size', type=int, default=32,
                        help='Batch size')
    parser.add_argument('--buffer-size', type=int, default=10000,
                        help='Replay buffer size')
    parser.add_argument('--gamma', type=float, default=0.99,
                        help='Discount factor')
    
    # Exploration
    parser.add_argument('--epsilon-decay', type=int, default=100000,
                        help='Epsilon decay steps')
    
    # Logging
    parser.add_argument('--log-freq', type=int, default=50,
                        help='Log every N episodes')
    parser.add_argument('--save-freq', type=int, default=500,
                        help='Save checkpoint every N episodes')
    parser.add_argument('--checkpoint-dir', type=str, default='checkpoints_vision',
                        help='Checkpoint directory')
    
    return parser.parse_args()


def main():
    args = parse_args()
    
    # Tạo config từ arguments
    config = VisionDQNConfig(
        num_episodes=args.episodes,
        lr=args.lr,
        batch_size=args.batch_size,
        buffer_size=args.buffer_size,
        gamma=args.gamma,
        epsilon_decay=args.epsilon_decay,
        log_freq=args.log_freq,
        save_freq=args.save_freq,
        checkpoint_dir=args.checkpoint_dir,
    )
    
    # Tạo trainer
    trainer = VisionDQNTrainer(config, resume_from=args.resume)
    
    # Train!
    trainer.train()


if __name__ == "__main__":
    main()
