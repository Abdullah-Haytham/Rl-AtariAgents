import torch
import numpy as np
import gymnasium as gym
import ale_py
import cv2
import copy

# Import your modules
from vae import VAE
from rnn import MDNRNN
from controller import Controller

# Force registration
gym.register_envs(ale_py)

# --- Configuration ---
LATENT_DIM = 32
HIDDEN_SIZE = 256
ACTION_DIM = 4
POPULATION_SIZE = 16  # How many agents per generation
SIGMA = 0.1           # How much to mutate weights (Noise level)
GENERATIONS = 50      # How long to train

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def preprocess(img):
    # SAME preprocessing as dataset.py
    img = img[35:195]
    img = img[::2, ::2]
    img = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    img = cv2.resize(img, (64, 64))
    return img / 255.0

def get_reward(env, vae, rnn, controller):
    total_reward = 0
    obs, _ = env.reset()
    
    # --- FIX: FORCE START THE GAME ---
    # Breakout waits for Action 1 (Fire) to launch the ball.
    # We force it here so the agent doesn't sit idle.
    obs, _, _, _, _ = env.step(1) 
    # ---------------------------------

    hidden = (torch.zeros(1, 1, HIDDEN_SIZE).to(device),
              torch.zeros(1, 1, HIDDEN_SIZE).to(device))
    
    done = False
    
    # We add a limit to prevent it from getting stuck in infinite loops
    step_limit = 1000 
    steps = 0

    while not done and steps < step_limit:
        steps += 1
        
        # 1. PROCESS VISION
        processed = preprocess(obs)
        frame = torch.from_numpy(processed).float().unsqueeze(0).unsqueeze(0).to(device)
        
        with torch.no_grad():
            mu, _ = vae.encode(frame)
            z = mu 
        
        # 2. DECIDE ACTION
        h_input = hidden[0].squeeze(0)
        action = controller.get_action(z, h_input)
        
        # 3. UPDATE MEMORY
        action_one_hot = torch.zeros(1, 1, ACTION_DIM).to(device)
        action_one_hot[0, 0, action] = 1.0
        z_input = z.unsqueeze(0)
        
        with torch.no_grad():
            _, _, _, hidden = rnn(z_input, action_one_hot, hidden)
        
        # 4. STEP ENVIRONMENT
        obs, reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated
        total_reward += reward
        
        # If the agent loses a life (ball drops), we might need to fire again.
        # But usually, one initial fire is enough for the first rally.
        
    return total_reward

# --- FASTER CONFIGURATION ---
# Change these numbers at the top of your file
POPULATION_SIZE = 16   # Was 16 (Much faster)
GENERATIONS = 50      # Was 50 (Enough for a demo)

def train():
    print(f"Training Controller on {device}...")
    
    # 1. Load Pre-trained Models
    vae = VAE(latent_dim=LATENT_DIM).to(device)
    vae.load_state_dict(torch.load("vae.pth", map_location=device))
    vae.eval()
    
    rnn = MDNRNN(latent_dim=LATENT_DIM, action_dim=ACTION_DIM, hidden_size=HIDDEN_SIZE).to(device)
    rnn.load_state_dict(torch.load("rnn.pth", map_location=device))
    rnn.eval()
    
    print("VAE and RNN loaded.")
    
    # 2. Initialize Controller
    best_controller = Controller(LATENT_DIM, HIDDEN_SIZE, ACTION_DIM).to(device)
    best_reward = -float('inf')
    
    try:
        env = gym.make("BreakoutNoFrameskip-v4")
    except:
        env = gym.make("ALE/Breakout-v5")

    print(f"Starting Evolution ({GENERATIONS} generations)...")
    
    for gen in range(GENERATIONS):
        print(f"\n--- Generation {gen+1}/{GENERATIONS} ---")
        candidates = []
        
        for i in range(POPULATION_SIZE):
            candidate = copy.deepcopy(best_controller)
            
            # Mutate weights
            with torch.no_grad():
                for param in candidate.parameters():
                    noise = torch.randn_like(param) * SIGMA
                    param.add_(noise)
            
            # Evaluate candidate
            reward = get_reward(env, vae, rnn, candidate)
            candidates.append((candidate, reward))
            
            # --- NEW: Print progress immediately ---
            print(f"  Agent {i+1}/{POPULATION_SIZE}: Reward = {reward}")
        
        # Sort and update best
        candidates.sort(key=lambda x: x[1], reverse=True)
        gen_best_controller, gen_best_reward = candidates[0]
        
        if gen_best_reward > best_reward:
            best_reward = gen_best_reward
            best_controller = gen_best_controller
            torch.save(best_controller.state_dict(), "controller.pth")
            print(f"  >> New Best! Reward: {best_reward}")
        else:
            print(f"  >> Best in Gen: {gen_best_reward} (Record: {best_reward})")

    print("Training Finished!")
    env.close()

if __name__ == "__main__":
    train()