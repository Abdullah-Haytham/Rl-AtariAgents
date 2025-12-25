import torch
import numpy as np
import gymnasium as gym
import ale_py
import cv2
from gymnasium.wrappers import RecordVideo
import random
# Import your architectures
from vae import VAE
from rnn import MDNRNN
from controller import Controller

# Force registration
gym.register_envs(ale_py)

# --- Configuration ---
LATENT_DIM = 32
HIDDEN_SIZE = 256
ACTION_DIM = 4
VIDEO_FOLDER = "./videos/videos_local_run/improved_agent"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def preprocess(img):
    img = img[35:195]
    img = img[::2, ::2]
    img = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    img = cv2.resize(img, (64, 64))
    return img / 255.0

def record_game():
    print(f"Loading models on {device}...")

    # 1. Load Trained Models
    vae = VAE(latent_dim=LATENT_DIM).to(device)
    vae.load_state_dict(torch.load("vae.pth", map_location=device))
    
    rnn = MDNRNN(latent_dim=LATENT_DIM, action_dim=ACTION_DIM, hidden_size=HIDDEN_SIZE).to(device)
    rnn.load_state_dict(torch.load("rnn.pth", map_location=device))
    
    controller = Controller(LATENT_DIM, HIDDEN_SIZE, ACTION_DIM).to(device)
    # Check if controller exists, otherwise use random
    try:
        controller.load_state_dict(torch.load("finetuned_controller.pth", map_location=device))
        print("Controller loaded successfully.")
    except FileNotFoundError:
        print("Warning: 'controller.pth' not found. Using random agent.")

    # 2. Setup Environment with Video Recording
    # render_mode="rgb_array" is REQUIRED for recording
    try:
        env = gym.make("SpaceInvadersNoFrameskip-v4", render_mode="rgb_array")
    except:
        env = gym.make("ALE/SpaceInvaders-v5", render_mode="rgb_array")

    # WRAPPER: Record every episode (we only run 1)
    trigger = lambda t: True 
    env = RecordVideo(env, video_folder=VIDEO_FOLDER, episode_trigger=trigger, disable_logger=False, name_prefix="world_model_agent")

    print("Starting recording...")
    seed = random.randint(0, 100000)
    print(f"Running with Seed: {seed}")
    obs, _ = env.reset(seed=seed)
    
    # Initialize Hidden State
    hidden = (torch.zeros(1, 1, HIDDEN_SIZE).to(device),
              torch.zeros(1, 1, HIDDEN_SIZE).to(device))
    
    done = False
    total_reward = 0
    
    while not done:
        # --- AGENT LOGIC ---
        processed = preprocess(obs)
        frame = torch.from_numpy(processed).float().unsqueeze(0).unsqueeze(0).to(device)
        
        with torch.no_grad():
            mu, _ = vae.encode(frame)
            z = mu
            
            # Get Action
            h_input = hidden[0].squeeze(0)
            action = controller.get_action(z, h_input)
            
            # Update RNN
            action_one_hot = torch.zeros(1, 1, ACTION_DIM).to(device)
            action_one_hot[0, 0, action] = 1.0
            z_input = z.unsqueeze(0)
            _, _, _, hidden = rnn(z_input, action_one_hot, hidden)

        # Step Environment
        obs, reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated
        total_reward += reward

    env.close()
    print(f"Game Over! Total Reward: {total_reward}")
    print(f"Video saved in {VIDEO_FOLDER}")

if __name__ == "__main__":
    record_game()
