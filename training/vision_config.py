from dataclasses import dataclass


@dataclass
class VisionDQNConfig:
    """Cấu hình hyperparameters cho Vision DQN training."""
    
    # Frame preprocessing
    frame_size: tuple = (84, 84)     # Kích thước frame sau resize
    num_frames: int = 4              # Số frame stack lại
    
    # Network architecture
    action_dim: int = 2              # 0: không flap, 1: flap
    hidden_dim: int = 512            # FC layer size
    
    # Training hyperparameters
    lr: float = 0.00025              # Chuẩn DQN paper
    gamma: float = 0.99              # Discount factor
    batch_size: int = 32             # Chuẩn DQN paper
    buffer_size: int = 10000         # Giảm vì state lớn (~560MB)
    
    # Exploration
    epsilon_start: float = 1.0
    epsilon_end: float = 0.01
    epsilon_decay: int = 100000      # Số steps để decay epsilon
    
    # Target network
    target_update_freq: int = 1000   # Update target mỗi 1000 steps
    
    # Training loop
    num_episodes: int = 10000
    max_steps_per_episode: int = 5000
    train_freq: int = 4              # Train mỗi 4 steps
    
    # Logging & saving
    log_freq: int = 50               # Log mỗi 50 episodes
    save_freq: int = 500             # Save checkpoint mỗi 500 episodes
    
    # Paths
    checkpoint_dir: str = "checkpoints_vision"
    log_dir: str = "logs"
    
    # Reward shaping
    reward_alive: float = 0.1
    reward_pass_pipe: float = 1.0
    reward_death: float = -1.0
