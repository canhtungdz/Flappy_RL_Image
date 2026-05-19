import torch
import torch.nn as nn
import torch.nn.functional as F


class QNetwork(nn.Module):
    """
    Q-Network cho DQN.
    
    Input: state vector [dx, dy, v] - 3 features
    Output: Q-values cho 2 actions [không flap, flap]
    """
    
    def __init__(self, state_dim: int = 3, action_dim: int = 2, hidden_dim: int = 128):
        """
        Args:
            state_dim: Số chiều của state (mặc định 3: dx, dy, v)
            action_dim: Số action có thể thực hiện (mặc định 2: 0=không flap, 1=flap)
            hidden_dim: Số neurons trong hidden layers
        """
        super(QNetwork, self).__init__()
        
        self.fc1 = nn.Linear(state_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, action_dim)
        
    def forward(self, state):
        """
        Forward pass.
        
        Args:
            state: tensor shape (batch_size, 3)
        
        Returns:
            Q-values: tensor shape (batch_size, 2)
        """
        x = F.relu(self.fc1(state))
        x = F.relu(self.fc2(x))
        q_values = self.fc3(x)
        return q_values


class CNNQNetwork(nn.Module):
    """
    Nature DQN CNN (2015) - Kiến trúc từ paper gốc của DeepMind.
    
    Input:  (batch, 4, 84, 84) — 4 stacked grayscale frames
    Output: (batch, action_dim) — Q-values cho mỗi action
    
    Architecture:
        Conv2D(4→32, 8×8, stride=4) → ReLU
        Conv2D(32→64, 4×4, stride=2) → ReLU  
        Conv2D(64→64, 3×3, stride=1) → ReLU
        Flatten → 3136
        FC(3136→512) → ReLU
        FC(512→action_dim)
    """
    
    def __init__(self, num_frames: int = 4, action_dim: int = 2, hidden_dim: int = 512):
        """
        Args:
            num_frames: Số frame stack (channels đầu vào), mặc định 4
            action_dim: Số actions, mặc định 2 (flap/no flap)
            hidden_dim: Số neurons trong FC layer, mặc định 512
        """
        super(CNNQNetwork, self).__init__()
        
        # 3 Convolutional layers (y hệt paper DeepMind 2015)
        self.conv1 = nn.Conv2d(num_frames, 32, kernel_size=8, stride=4)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=4, stride=2)
        self.conv3 = nn.Conv2d(64, 64, kernel_size=3, stride=1)
        
        # Tính kích thước output sau conv layers
        # Input: (4, 84, 84)
        # Conv1: (84-8)/4 + 1 = 20 → (32, 20, 20)
        # Conv2: (20-4)/2 + 1 = 9  → (64, 9, 9)
        # Conv3: (9-3)/1 + 1 = 7   → (64, 7, 7)
        # Flatten: 64 * 7 * 7 = 3136
        self.conv_output_size = 64 * 7 * 7  # 3136
        
        # 2 Fully-connected layers
        self.fc1 = nn.Linear(self.conv_output_size, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, action_dim)
    
    def forward(self, state):
        """
        Forward pass.
        
        Args:
            state: tensor shape (batch_size, 4, 84, 84), float32, normalized [0, 1]
            
        Returns:
            Q-values: tensor shape (batch_size, action_dim)
        """
        x = F.relu(self.conv1(state))
        x = F.relu(self.conv2(x))
        x = F.relu(self.conv3(x))
        x = x.view(x.size(0), -1)  # Flatten: (batch, 64, 7, 7) → (batch, 3136)
        x = F.relu(self.fc1(x))
        q_values = self.fc2(x)
        return q_values

