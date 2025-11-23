# scripts/run_agent.py
import asyncio
import os
import sys

# Thêm thư mục gốc (flappy_rl) vào sys.path để import được
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.append(ROOT_DIR)

from FlapPyBird.src.flappy import Flappy
from agent.dqn_agent import DQNAgent

async def main():
    agent = DQNAgent()
    
    # Thử load từ các checkpoint có sẵn
    checkpoint_paths = [
        "saved_model/best_model_10000_ep.pth",
        "checkpoints/best_model.pth",
        "checkpoints/final_model.pth"
    ]
    
    loaded = False
    for path in checkpoint_paths:
        if os.path.exists(path):
            agent.load(path)
            print(f"✓ Loaded model from: {path}")
            loaded = True
            break
    
    if not loaded:
        print("❌ No checkpoint found! Train a model first:")
        print("   python3 scripts/train_dqn.py --episodes 1000")
        return
    
    print("=" * 50)
    print("Running DQN Agent")
    print("=" * 50)
    
    # Chạy 5 episodes
    scores = []
    for i in range(5):
        game = Flappy()
        score = await game.play(agent=agent)  # ← FIX: Dùng agent
        scores.append(score)
        print(f"Episode {i+1}: Score = {score}")
    
    print()
    print(f"Average: {sum(scores)/len(scores):.1f}")
    print(f"Max: {max(scores)}")

if __name__ == "__main__":
    asyncio.run(main())
