import numpy as np
from collections import deque


class FrameStacker:
    """
    Stack N frame liên tiếp để model nhận biết chuyển động.
    
    Từ 1 frame tĩnh, CNN không biết chim đang bay lên hay rơi xuống.
    Nhưng từ 4 frame liên tiếp, CNN suy ra được vận tốc và hướng di chuyển.
    
    Input: single frame (84, 84) uint8
    Output: stacked frames (4, 84, 84) uint8
    """
    
    def __init__(self, num_frames: int = 4, frame_size: tuple = (84, 84)):
        """
        Args:
            num_frames: Số frame stack lại (mặc định 4, chuẩn DeepMind Atari)
            frame_size: Kích thước mỗi frame (H, W)
        """
        self.num_frames = num_frames
        self.frame_size = frame_size
        self.frames = deque(maxlen=num_frames)
    
    def reset(self, initial_frame: np.ndarray) -> np.ndarray:
        """
        Khi bắt đầu episode mới, fill N copies của frame đầu tiên.
        
        Args:
            initial_frame: Frame đầu tiên, shape (84, 84), dtype uint8
            
        Returns:
            Stacked frames, shape (4, 84, 84), dtype uint8
        """
        self.frames.clear()
        for _ in range(self.num_frames):
            self.frames.append(initial_frame.copy())
        return self.get_state()
    
    def push(self, frame: np.ndarray) -> np.ndarray:
        """
        Thêm frame mới, tự động loại frame cũ nhất (deque maxlen).
        
        Args:
            frame: Frame mới, shape (84, 84), dtype uint8
            
        Returns:
            Stacked frames, shape (4, 84, 84), dtype uint8
        """
        self.frames.append(frame.copy())
        return self.get_state()
    
    def get_state(self) -> np.ndarray:
        """
        Trả về stacked frames hiện tại.
        
        Returns:
            np.ndarray shape (num_frames, 84, 84), dtype uint8
        """
        return np.array(self.frames, dtype=np.uint8)
