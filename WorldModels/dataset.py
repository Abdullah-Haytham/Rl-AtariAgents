import gymnasium as gym
import numpy as np
import cv2
import ale_py

# Preprocessing function to simplify the frame (grayscale + resize)
def preprocess(img):
    img = img[35:195] # Crop game area
    img = img[::2, ::2] # Downsample
    img = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    img = cv2.resize(img, (64, 64))
    return img / 255.0

env = gym.make("SpaceInvadersNoFrameskip-v4")
obs = env.reset()

data_obs = []
data_action = []

print("Collecting data...")
for i in range(100000): # Collect 10k frames
    action = env.action_space.sample() # Random action
    obs, reward, terminated, truncated, info= env.step(action)
    
    processed_obs = preprocess(obs)
    data_obs.append(processed_obs)
    data_action.append(action)
    
    if terminated or truncated:
        obs,info = env.reset()

# Save data for Phase 2
np.savez_compressed("space_data.npz", obs=data_obs, action=data_action)
print("Data saved!")