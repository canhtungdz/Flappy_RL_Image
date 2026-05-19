import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from typing import Optional
import os

from .neural_network import QNetwork
from .replay_buffer import ReplayBuffer


class DQNAgent:
    """
    Deep Q-Network Agent cho Flappy Bird.
    
    Sử dụng:
    - Experience Replay
    - Target Network
    - Epsilon-greedy exploration
    """
    
    def __init__(
        self,
        state_dim: int = 3,
        action_dim: int = 2,
        hidden_dim: int = 128,
        lr: float = 0.0001,
        gamma: float = 0.99,
        epsilon_start: float = 1.0,
        epsilon_end: float = 0.01,
        epsilon_decay: int = 100000,
        buffer_size: int = 100000,
        batch_size: int = 64,
        target_update_freq: int = 1000,
        device: Optional[str] = None,
        max_loss_history: int = 10000  # Thêm giới hạn
    ):
        """
        Args:
            state_dim: Số chiều của state (3: dx, dy, v)
            action_dim: Số actions (2: không flap, flap)
            hidden_dim: Số neurons trong hidden layers
            lr: Learning rate
            gamma: Discount factor
            epsilon_start: Epsilon ban đầu cho exploration
            epsilon_end: Epsilon cuối cùng
            epsilon_decay: Số steps để decay epsilon
            buffer_size: Kích thước replay buffer
            batch_size: Kích thước mini-batch
            target_update_freq: Tần suất update target network (steps)
            device: 'cuda' hoặc 'cpu', None = auto detect
        """
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.gamma = gamma
        self.batch_size = batch_size
        self.target_update_freq = target_update_freq
        
        # Device
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)
        
        # Q-Networks
        self.policy_net = QNetwork(state_dim, action_dim, hidden_dim).to(self.device)
        self.target_net = QNetwork(state_dim, action_dim, hidden_dim).to(self.device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()
        
        # Optimizer
        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=lr)
        
        # Replay buffer
        self.memory = ReplayBuffer(buffer_size)
        
        # Epsilon-greedy parameters
        self.epsilon_start = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay
        self.steps_done = 0
        
        # Training stats với giới hạn
        self.loss_history = []
        self.max_loss_history = max_loss_history
    
    def select_action(self, state: np.ndarray, training: bool = True) -> int:
        """
        Chọn action sử dụng epsilon-greedy policy.
        
        Args:
            state: State hiện tại [dx, dy, v]
            training: Nếu False, không exploration (epsilon = 0)
            
        Returns:
            action: 0 (không flap) hoặc 1 (flap)
        """
        # Epsilon decay
        epsilon = self.epsilon_end + (self.epsilon_start - self.epsilon_end) * \
                  np.exp(-1. * self.steps_done / self.epsilon_decay)
        
        if training:
            self.steps_done += 1
        
        # Epsilon-greedy
        if training and np.random.random() < epsilon:
            return np.random.randint(self.action_dim)
        
        # Greedy action
        with torch.no_grad():
            state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
            q_values = self.policy_net(state_tensor)
            action = q_values.argmax(dim=1).item()
        
        return action
    
    def store_transition(self, state: np.ndarray, action: int, reward: float,
                        next_state: np.ndarray, done: bool):
        """
        Lưu transition vào replay buffer.
        """
        self.memory.push(state, action, reward, next_state, done)
    
    def train_step(self) -> Optional[float]:
        """
        Thực hiện một bước training.
        
        Returns:
            loss: Loss value nếu có training, None nếu buffer chưa đủ
        """
        if len(self.memory) < self.batch_size:
            return None
        
        # Sample mini-batch
        states, actions, rewards, next_states, dones = self.memory.sample(self.batch_size)
        
        # Convert to tensors
        states = torch.FloatTensor(states).to(self.device)
        actions = torch.LongTensor(actions).unsqueeze(1).to(self.device)
        rewards = torch.FloatTensor(rewards).unsqueeze(1).to(self.device)
        next_states = torch.FloatTensor(next_states).to(self.device)
        dones = torch.FloatTensor(dones).unsqueeze(1).to(self.device)
        
        # Current Q-values
        current_q_values = self.policy_net(states).gather(1, actions)
        
        # Target Q-values
        with torch.no_grad():
            next_q_values = self.target_net(next_states).max(1)[0].unsqueeze(1)
            target_q_values = rewards + (1 - dones) * self.gamma * next_q_values
        
        # Loss
        loss = nn.MSELoss()(current_q_values, target_q_values)
        
        # Optimize
        self.optimizer.zero_grad()
        loss.backward()
        # Gradient clipping
        torch.nn.utils.clip_grad_norm_(self.policy_net.parameters(), 10)
        self.optimizer.step()
        
        # Update target network
        if self.steps_done % self.target_update_freq == 0:
            self.target_net.load_state_dict(self.policy_net.state_dict())
        
        loss_value = loss.item()
        
        # Giới hạn loss history
        self.loss_history.append(loss_value)
        if len(self.loss_history) > self.max_loss_history:
            self.loss_history.pop(0)
        
        return loss_value
    
    def save(self, path: str):
        """Lưu model weights."""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save({
            'policy_net_state_dict': self.policy_net.state_dict(),
            'target_net_state_dict': self.target_net.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'steps_done': self.steps_done,
            'loss_history': self.loss_history
        }, path)
        print(f"Model saved to {path}")
    
    def load(self, path: str):
        """Load model weights."""
        checkpoint = torch.load(path, map_location=self.device)
        self.policy_net.load_state_dict(checkpoint['policy_net_state_dict'])
        self.target_net.load_state_dict(checkpoint['target_net_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.steps_done = checkpoint['steps_done']
        self.loss_history = checkpoint.get('loss_history', [])
        print(f"Model loaded from {path}")


class VisionDQNAgent:
    """
    Vision-based DQN Agent cho Flappy Bird.
    
    Sử dụng CNN (Nature DQN 2015) để học trực tiếp từ pixel.
    Input: frame ảnh grayscale 84×84
    
    Khác biệt so với DQNAgent:
    - Dùng CNNQNetwork thay vì QNetwork
    - Tích hợp FrameStacker (stack 4 frames)
    - State lưu dạng uint8 trong replay buffer để tiết kiệm memory
    - Normalize sang float32 [0,1] chỉ khi inference/training
    """
    
    def __init__(
        self,
        num_frames: int = 4,
        action_dim: int = 2,
        hidden_dim: int = 512,
        lr: float = 0.00025,
        gamma: float = 0.99,
        epsilon_start: float = 1.0,
        epsilon_end: float = 0.01,
        epsilon_decay: int = 100000,
        buffer_size: int = 10000,
        batch_size: int = 32,
        target_update_freq: int = 1000,
        device: Optional[str] = None,
        max_loss_history: int = 10000
    ):
        """
        Args:
            num_frames: Số frame stack lại (4 = chuẩn DeepMind)
            action_dim: Số actions (2: không flap, flap)
            hidden_dim: Số neurons trong FC layers
            lr: Learning rate (0.00025 = chuẩn DQN paper)
            gamma: Discount factor
            epsilon_start: Epsilon ban đầu cho exploration
            epsilon_end: Epsilon cuối cùng
            epsilon_decay: Số steps để decay epsilon
            buffer_size: Kích thước replay buffer (nhỏ hơn vì state lớn)
            batch_size: Kích thước mini-batch
            target_update_freq: Tần suất update target network
            device: 'cuda' hoặc 'cpu', None = auto detect
        """
        self.num_frames = num_frames
        self.action_dim = action_dim
        self.gamma = gamma
        self.batch_size = batch_size
        self.target_update_freq = target_update_freq
        
        # Device
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)
        
        # CNN Q-Networks
        from .neural_network import CNNQNetwork
        self.policy_net = CNNQNetwork(num_frames, action_dim, hidden_dim).to(self.device)
        self.target_net = CNNQNetwork(num_frames, action_dim, hidden_dim).to(self.device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()
        
        # Optimizer
        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=lr)
        
        # Replay buffer (giữ nguyên, state shape tự thay đổi)
        self.memory = ReplayBuffer(buffer_size)
        
        # Frame stacker
        from .frame_stacker import FrameStacker
        self.frame_stacker = FrameStacker(num_frames=num_frames)
        
        # Epsilon-greedy parameters
        self.epsilon_start = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay
        self.steps_done = 0
        
        # Training stats
        self.loss_history = []
        self.max_loss_history = max_loss_history
    
    def reset(self, initial_frame: np.ndarray) -> np.ndarray:
        """
        Reset frame stacker khi bắt đầu episode mới.
        
        Args:
            initial_frame: Frame đầu tiên, shape (84, 84), dtype uint8
            
        Returns:
            Stacked state, shape (4, 84, 84), dtype uint8
        """
        return self.frame_stacker.reset(initial_frame)
    
    def select_action(self, frame: np.ndarray, training: bool = True) -> int:
        """
        Nhận 1 frame mới → stack → CNN → action.
        
        Args:
            frame: Frame mới, shape (84, 84), dtype uint8
            training: Nếu False, không exploration (epsilon = 0)
            
        Returns:
            action: 0 (không flap) hoặc 1 (flap)
        """
        # Stack frame
        state = self.frame_stacker.push(frame)  # (4, 84, 84) uint8
        
        # Epsilon decay
        epsilon = self.epsilon_end + (self.epsilon_start - self.epsilon_end) * \
                  np.exp(-1. * self.steps_done / self.epsilon_decay)
        
        if training:
            self.steps_done += 1
        
        # Epsilon-greedy
        if training and np.random.random() < epsilon:
            return np.random.randint(self.action_dim)
        
        # Greedy action
        with torch.no_grad():
            # Normalize uint8 → float32 [0, 1]
            state_float = state.astype(np.float32) / 255.0
            state_tensor = torch.FloatTensor(state_float).unsqueeze(0).to(self.device)
            q_values = self.policy_net(state_tensor)
            action = q_values.argmax(dim=1).item()
        
        return action
    
    def get_current_state(self) -> np.ndarray:
        """Trả về stacked state hiện tại (uint8)."""
        return self.frame_stacker.get_state()
    
    def store_transition(self, state: np.ndarray, action: int, reward: float,
                        next_state: np.ndarray, done: bool):
        """
        Lưu transition vào replay buffer.
        State được lưu dạng uint8 để tiết kiệm memory.
        
        Args:
            state: shape (4, 84, 84), dtype uint8
            action: 0 hoặc 1
            reward: float
            next_state: shape (4, 84, 84), dtype uint8
            done: bool
        """
        self.memory.push(state, action, reward, next_state, done)
    
    def train_step(self) -> Optional[float]:
        """
        Thực hiện một bước training.
        
        Returns:
            loss: Loss value nếu có training, None nếu buffer chưa đủ
        """
        if len(self.memory) < self.batch_size:
            return None
        
        # Sample mini-batch
        states, actions, rewards, next_states, dones = self.memory.sample(self.batch_size)
        
        # Convert to tensors và normalize [0, 255] → [0, 1]
        states = torch.FloatTensor(states / 255.0).to(self.device)
        actions = torch.LongTensor(actions).unsqueeze(1).to(self.device)
        rewards = torch.FloatTensor(rewards).unsqueeze(1).to(self.device)
        next_states = torch.FloatTensor(next_states / 255.0).to(self.device)
        dones = torch.FloatTensor(dones).unsqueeze(1).to(self.device)
        
        # Current Q-values
        current_q_values = self.policy_net(states).gather(1, actions)
        
        # Target Q-values
        with torch.no_grad():
            next_q_values = self.target_net(next_states).max(1)[0].unsqueeze(1)
            target_q_values = rewards + (1 - dones) * self.gamma * next_q_values
        
        # Loss
        loss = nn.MSELoss()(current_q_values, target_q_values)
        
        # Optimize
        self.optimizer.zero_grad()
        loss.backward()
        # Gradient clipping
        torch.nn.utils.clip_grad_norm_(self.policy_net.parameters(), 10)
        self.optimizer.step()
        
        # Update target network
        if self.steps_done % self.target_update_freq == 0:
            self.target_net.load_state_dict(self.policy_net.state_dict())
        
        loss_value = loss.item()
        
        # Giới hạn loss history
        self.loss_history.append(loss_value)
        if len(self.loss_history) > self.max_loss_history:
            self.loss_history.pop(0)
        
        return loss_value
    
    def save(self, path: str):
        """Lưu model weights."""
        os.makedirs(os.path.dirname(path) if os.path.dirname(path) else '.', exist_ok=True)
        torch.save({
            'policy_net_state_dict': self.policy_net.state_dict(),
            'target_net_state_dict': self.target_net.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'steps_done': self.steps_done,
            'loss_history': self.loss_history
        }, path)
        print(f"Vision model saved to {path}")
    
    def load(self, path: str):
        """Load model weights."""
        checkpoint = torch.load(path, map_location=self.device)
        self.policy_net.load_state_dict(checkpoint['policy_net_state_dict'])
        self.target_net.load_state_dict(checkpoint['target_net_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.steps_done = checkpoint['steps_done']
        self.loss_history = checkpoint.get('loss_history', [])
        print(f"Vision model loaded from {path}")

