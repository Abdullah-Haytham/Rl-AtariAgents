import gymnasium as gym
import ale_py
import torch
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_atari_env
from stable_baselines3.common.vec_env import VecFrameStack

# --- CONFIGURATION ---
MODEL_PATH = "policy.pth"  # Point this to your downloaded file
ENV_ID = "SpaceInvadersNoFrameskip-v4"

# 1. Setup Environment (MUST match training config)
# render_mode="human" allows you to see the game window popup
print("--- Setting up Environment ---")
gym.register_envs(ale_py)

# We create 1 environment for playing
env = make_atari_env(ENV_ID, n_envs=1, seed=42, env_kwargs={"render_mode": "human"})
env = VecFrameStack(env, n_stack=4)

# 2. Initialize a "Empty" PPO Agent
# We need to tell it the shape of the inputs/outputs so it builds the network
print("--- Building Network Architecture ---")
model = PPO(
    "CnnPolicy",
    env,
    verbose=1,
    device="auto" # Will use GPU if you have it, else CPU
)

# 3. Transplant the Weights (The "Brain Surgery")
print(f"--- Loading Weights from {MODEL_PATH} ---")

# Load the state dictionary
saved_policy = torch.load(MODEL_PATH, map_location=model.device)

# Stable-Baselines3 saves the policy state dict directly in policy.pth
# We load it into the model's policy network
model.policy.load_state_dict(saved_policy)

print("✅ Model Loaded Successfully!")

# 4. Play the Game!
print("--- Starting Game (Press Ctrl+C to stop) ---")
obs = env.reset()
total_score = 0

try:
    while True:
        # deterministic=False adds the "twitchiness" that got you the 164 score
        # deterministic=True is the "Robot Mode" that got 9.0 score
        action, _ = model.predict(obs, deterministic=False) 
        
        obs, reward, done, info = env.step(action)
        total_score += reward[0]
        
        # Slow down slightly if it's too fast to watch (optional)
        # import time; time.sleep(0.01)

        if done[0]:
            print(f"Game Finished! Score: {total_score}")
            total_score = 0
            obs = env.reset()

except KeyboardInterrupt:
    print("\nGame Stopped by User.")
    env.close()