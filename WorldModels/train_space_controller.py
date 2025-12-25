import torch
import gymnasium as gym
import cv2
import numpy as np
import ale_py

# Import your modules
from vae import VAE
from rnn import MDNRNN
from controller import Controller

# Register environments
gym.register_envs(ale_py)

# --- CONFIG ---
LATENT_DIM = 32
HIDDEN_SIZE = 256
ACTION_DIM = 4
device = torch.device("cpu") # Force CPU for testing visualization

def preprocess(img):
    # MUST match your training data preprocessing exactly
    img = img[35:195] 
    img = img[::2, ::2]
    img = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    img = cv2.resize(img, (64, 64))
    return img / 255.0

def test_pipeline():
    print("--- Loading Models for Test ---")
    
    # 1. Load VAE
    try:
        vae = VAE(latent_dim=LATENT_DIM).to(device)
        vae.load_state_dict(torch.load("vae.pth", map_location=device))
        print("✅ VAE Loaded")
    except Exception as e:
        print(f"❌ VAE Failed: {e}")
        return

    # 2. Load RNN
    try:
        rnn = MDNRNN(latent_dim=LATENT_DIM, action_dim=ACTION_DIM, hidden_size=HIDDEN_SIZE).to(device)
        rnn.load_state_dict(torch.load("rnn.pth", map_location=device))
        print("✅ RNN Loaded")
    except Exception as e:
        print(f"❌ RNN Failed: {e}")
        return

    # 3. Create a Random Controller
    controller = Controller(LATENT_DIM, HIDDEN_SIZE, ACTION_DIM).to(device)
    print("✅ Controller Initialized (Random Weights)")

    # 4. Start Environment with Render
    try:
        # Try different names depending on installed version
        env = gym.make("SpaceInvadersNoFrameskip-v4", render_mode="human")
    except:
        env = gym.make("ALE/SpaceInvaders-v5", render_mode="human")
        
    print("\n--- Starting Simulation ---")
    obs, _ = env.reset()
    
    # Force fire to start game
    obs, _, _, _, _ = env.step(1)
    
    hidden = (torch.zeros(1, 1, HIDDEN_SIZE).to(device),
              torch.zeros(1, 1, HIDDEN_SIZE).to(device))

    total_reward = 0
    for step in range(300): # Run for 300 frames
        env.render()
        
        # Pipeline check
        processed = preprocess(obs)
        frame = torch.from_numpy(processed).float().unsqueeze(0).unsqueeze(0).to(device)
        
        with torch.no_grad():
            mu, logvar = vae.encode(frame)
            z = mu # Use mean for testing
            
        # Get Action
        action = controller.get_action(z, hidden[0].squeeze(0))
        
        # Update RNN
        action_one_hot = torch.zeros(1, 1, ACTION_DIM).to(device)
        # Ensure action doesn't exceed dimensions (Space Invaders has 6 actions normally)
        safe_action = action if action < ACTION_DIM else 0 
        action_one_hot[0, 0, safe_action] = 1.0
        
        z_input = z.unsqueeze(0)
        with torch.no_grad():
            _, _, _, hidden = rnn(z_input, action_one_hot, hidden)

        obs, reward, terminated, truncated, _ = env.step(action)
        total_reward += reward
        
        if step % 50 == 0:
            print(f"Step {step}: Action={action}, Reward={reward}")
            print(f"   -> z stats: Mean={z.mean().item():.4f}, Std={z.std().item():.4f}")

        if terminated or truncated:
            print("Game Over")
            break
            
    print(f"\nTest Finished. Total Reward: {total_reward}")
    env.close()

if __name__ == "__main__":
    test_pipeline()