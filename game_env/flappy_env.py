import numpy as np
import pygame

from FlapPyBird.src.flappy import Flappy
from FlapPyBird.src.entities import (
    Background,
    Floor,
    Pipes,
    Player,
    PlayerMode,
    Score,
)


class FlappyBirdEnv:
    """
    Flappy Bird environment với interface chuẩn Gym.
    
    Bọc game FlapPyBird thành interface step-based:
    - reset() → frame (84×84, uint8)
    - step(action) → (frame, reward, done)
    
    Frame được capture trực tiếp từ pygame surface (internal capture),
    preprocess: RGB → Grayscale → Resize 84×84.
    
    Usage:
        env = FlappyBirdEnv(render=False)
        frame = env.reset()
        while not done:
            action = agent.select_action(frame)
            frame, reward, done = env.step(action)
        env.close()
    """
    
    def __init__(
        self,
        render: bool = False,
        frame_size: tuple = (84, 84),
        reward_alive: float = 0.1,
        reward_pass_pipe: float = 1.0,
        reward_death: float = -1.0
    ):
        """
        Args:
            render: True = hiển thị game lên màn hình, False = headless
            frame_size: Kích thước frame sau resize (H, W)
            reward_alive: Reward cho mỗi step sống
            reward_pass_pipe: Reward bonus khi qua ống
            reward_death: Reward khi chết
        """
        self.render_mode = render
        self.frame_size = frame_size
        self.reward_alive = reward_alive
        self.reward_pass_pipe = reward_pass_pipe
        self.reward_death = reward_death
        
        # Tạo game instance
        self.game = Flappy(headless=not render)
        
        # Game state tracking
        self.score_value = 0
        self.prev_score = 0
        self.steps = 0
        
        # Pre-create resize surface để tránh tạo lại mỗi frame
        self._resize_surface = pygame.Surface(frame_size)
    
    def reset(self) -> np.ndarray:
        """
        Khởi tạo lại game, trả về frame đầu tiên.
        
        Returns:
            frame: np.ndarray shape (84, 84), dtype uint8, grayscale [0, 255]
        """
        # Khởi tạo game entities
        self.game.background = Background(self.game.config)
        self.game.floor = Floor(self.game.config)
        self.game.player = Player(self.game.config)
        self.game.pipes = Pipes(self.game.config)
        self.game.score = Score(self.game.config)
        
        # Reset game state
        self.game.score.reset()
        self.game.player.set_mode(PlayerMode.NORMAL)
        
        # Reset tracking
        self.score_value = 0
        self.prev_score = 0
        self.steps = 0
        
        # Render frame đầu tiên lên surface
        self._render_frame()
        
        # Capture và preprocess
        return self._get_frame()
    
    def step(self, action: int) -> tuple:
        """
        Thực hiện action và trả về kết quả.
        
        Args:
            action: 0 = không flap, 1 = flap
            
        Returns:
            tuple: (frame, reward, done)
                - frame: np.ndarray (84, 84), uint8
                - reward: float
                - done: bool
        """
        # Execute action
        if action == 1:
            self.game.player.flap()
        
        # Update game state (tick tất cả entities)
        self._render_frame()
        
        # Check collision
        done = self.game.player.collided(self.game.pipes, self.game.floor)
        
        # Check score
        for pipe in self.game.pipes.upper:
            if self.game.player.crossed(pipe):
                self.game.score.add()
        
        # Calculate reward
        reward = self.reward_alive
        if self.game.score.score > self.prev_score:
            reward += self.reward_pass_pipe
            self.prev_score = self.game.score.score
        if done:
            reward = self.reward_death
        
        self.score_value = self.game.score.score
        self.steps += 1
        
        # Update display nếu render mode
        if self.render_mode:
            pygame.display.update()
            self.game.config.tick()
        
        # Capture frame
        frame = self._get_frame()
        
        return frame, reward, done
    
    def _render_frame(self):
        """Render tất cả entities lên surface."""
        self.game.background.tick()
        self.game.floor.tick()
        self.game.pipes.tick()
        self.game.score.tick()
        self.game.player.tick()
    
    def _get_frame(self) -> np.ndarray:
        """
        Capture frame hiện tại từ pygame surface và preprocess.
        
        Pipeline:
        1. pygame.surfarray.array3d() → RGB (W, H, 3)
        2. Transpose → (H, W, 3)
        3. Grayscale: 0.2989*R + 0.5870*G + 0.1140*B
        4. Resize: pygame.transform.smoothscale → (84, 84)
        5. Return uint8 [0, 255]
        
        Returns:
            np.ndarray shape (84, 84), dtype uint8
        """
        # Lấy screen surface hiện tại
        screen = self.game.config.screen
        
        # Resize bằng pygame (tránh phụ thuộc cv2)
        pygame.transform.smoothscale(screen, self.frame_size, self._resize_surface)
        
        # Lấy pixel array từ resized surface: shape (W, H, 3)
        rgb_array = pygame.surfarray.array3d(self._resize_surface)
        
        # Transpose: (W, H, 3) → (H, W, 3)
        rgb_array = rgb_array.transpose(1, 0, 2)
        
        # Convert to grayscale: (H, W)
        gray = np.dot(rgb_array[..., :3], [0.2989, 0.5870, 0.1140])
        
        return gray.astype(np.uint8)
    
    def get_score(self) -> int:
        """Trả về score hiện tại."""
        return self.score_value
    
    def close(self):
        """Dọn dẹp resources."""
        pass  # pygame cleanup sẽ được xử lý bởi Flappy
