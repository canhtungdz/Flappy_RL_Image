# scripts/run_agent.py
"""
Chạy agent chơi Flappy Bird (evaluation mode, có hiển thị).

Hỗ trợ cả state-based DQN và vision-based DQN.
"""
import asyncio
import os
import sys
import argparse

# Thêm thư mục gốc (flappy_rl) vào sys.path để import được
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.append(ROOT_DIR)

import pygame


def run_state_based():
    """Chạy DQN agent cũ (state-based, đọc tọa độ trực tiếp)."""
    from FlapPyBird.src.flappy import Flappy
    from agent.dqn_agent import DQNAgent
    
    async def main():
        game = Flappy()
        agent = DQNAgent()
        agent.load("saved_model/best_model_10000_ep.pth")
        
        print(f"Playing with State-based DQN Agent")
        print("Press SPACE or Click to start")
        print("Press ESC to quit")
        
        await game.start(agent=agent)
    
    asyncio.run(main())


def run_vision_based(model_path: str):
    """Chạy Vision DQN agent (đọc pixel từ màn hình game)."""
    from game_env.flappy_env import FlappyBirdEnv
    from agent.dqn_agent import VisionDQNAgent
    
    # Tạo agent và load model
    agent = VisionDQNAgent()
    agent.load(model_path)
    
    # Tạo environment với render mode
    env = FlappyBirdEnv(render=True)
    
    print(f"Playing with Vision DQN Agent")
    print(f"Model: {model_path}")
    print("Close window to quit")
    print()
    
    try:
        while True:  # Loop để chơi nhiều game
            # Reset
            frame = env.reset()
            state = agent.reset(frame)
            
            done = False
            total_reward = 0
            steps = 0
            
            while not done:
                # Handle pygame events (quit, etc.)
                for event in pygame.event.get():
                    if event.type == pygame.QUIT or (
                        event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE
                    ):
                        env.close()
                        print(f"\nFinal score: {env.get_score()}")
                        return
                
                # Agent chọn action từ stacked state
                action = agent.select_action(state, training=False)
                
                # Step environment
                frame, reward, done = env.step(action)
                state = agent.frame_stacker.push(frame)
                total_reward += reward
                steps += 1
            
            score = env.get_score()
            print(f"Score: {score} | Steps: {steps} | Total Reward: {total_reward:.2f}")
            
            # Đợi một chút trước game tiếp theo
            pygame.time.wait(1000)
    
    except KeyboardInterrupt:
        print("\nStopped by user")
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description="Run Flappy Bird agent")
    parser.add_argument('--mode', type=str, default='vision',
                        choices=['state', 'vision'],
                        help='Agent mode: state (coordinate-based) or vision (pixel-based)')
    parser.add_argument('--model', type=str, default=None,
                        help='Path to model weights file (.pth)')
    
    args = parser.parse_args()
    
    if args.mode == 'state':
        run_state_based()
    else:
        model_path = args.model or "checkpoints_vision/vision_best.pth"
        if not os.path.exists(model_path):
            print(f"Error: Model file not found: {model_path}")
            print("Train a model first with: python scripts/train_vision.py")
            sys.exit(1)
        run_vision_based(model_path)


if __name__ == "__main__":
    main()
