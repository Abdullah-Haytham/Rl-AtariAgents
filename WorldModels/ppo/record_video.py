import gymnasium as gym
import ale_py
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import VecFrameStack, VecVideoRecorder, DummyVecEnv
from stable_baselines3.common.atari_wrappers import AtariWrapper

# --- CONFIGURATION ---
MODEL_PATH = "policy.pth"
ENV_ID = "SpaceInvadersNoFrameskip-v4"
VIDEO_FOLDER = "videos/"
VIDEO_LENGTH = 10000  # Set high to ensure it captures the full 3-life game

print("--- Setting up Environment for Full Game Recording ---")
gym.register_envs(ale_py)

def make_env():
    # 1. Create the base environment
    env = gym.make(ENV_ID, render_mode="rgb_array")
    
    # 2. Apply Atari Preprocessing BUT disable "terminal_on_life_loss"
    # This allows the agent to die and respawn without stopping the video/episode
    env = AtariWrapper(env, terminal_on_life_loss=False, clip_reward=False)
    return env

# 3. Vectorize and Stack Frames (Required for PPO)
env = DummyVecEnv([make_env])
env = VecFrameStack(env, n_stack=4)

# 4. Add Video Recorder
print(f"--- Setting up Recorder in '{VIDEO_FOLDER}' ---")
env = VecVideoRecorder(
    env,
    VIDEO_FOLDER,
    record_video_trigger=lambda x: x == 0, # Start recording instantly
    video_length=VIDEO_LENGTH,
    name_prefix="ppo-full-game-3lives"
)

# 5. Load Model
print("--- Loading Agent Weights ---")
model = PPO("CnnPolicy", env, verbose=1, device="auto")
saved_policy = torch.load(MODEL_PATH, map_location=model.device)
try:
    model.policy.load_state_dict(saved_policy)
except:
    model.policy.load_state_dict(saved_policy['policy_state_dict'])
print("✅ Agent Loaded!")

# 6. Run the Game
print("--- Action! Recording started... ---")
obs = env.reset()
done = False
current_len = 0

try:
    while current_len < VIDEO_LENGTH:
        # deterministic=False allows the "twitchy" high-score behavior
        action, _ = model.predict(obs, deterministic=True)
        obs, _, done, info = env.step(action)
        current_len += 1
        #slow down slightly if needed
        import time
        time.sleep(0.01)
        # If the FULL GAME is over (all 3 lives gone), stop.
        if done[0]:
            print("🎬 Game Over! Stopping recording.")
            break

except KeyboardInterrupt:
    print("\nStopped by user.")

env.close()
print(f"✅ Video saved to '{VIDEO_FOLDER}'. Check for 'ppo-full-game-3lives...mp4'")