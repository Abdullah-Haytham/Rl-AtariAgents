import torch
import torch.nn.utils as torch_utils
import numpy as np
import gymnasium as gym
import ale_py
import cv2
import cma
import os
import multiprocessing
import wandb
import sys

# --- IMPORT YOUR MODULES ---
# Ensure vae.py, rnn.py, and controller.py are in this folder
from vae import VAE
from rnn import MDNRNN
from controller import Controller

# Force registration
gym.register_envs(ale_py)

# --- CONFIGURATION FOR FINE-TUNING ---
LATENT_DIM = 32
HIDDEN_SIZE = 256
ACTION_DIM = 4
POPULATION_SIZE = 96   
GENERATIONS = 30       # Short run just to polish
SIGMA_INIT = 0.05      # <--- LOW NOISE (The Secret Weapon)
DEVICE = torch.device("cpu")

# Model file to load (The 410.0 Agent)
LOAD_MODEL_PATH = "controller.pth" 
# Note: If your file is named 'controller.pth', change the line above.

# --- WANDB CONFIG ---
WANDB_PROJECT = "world-models-spaceinvaders"
WANDB_RUN_NAME = "cma-finetune-410"
WANDB_KEY = "577a8e5bee57fd700dda7f14a323deb97f00bf26" 

# --- WORKER GLOBAL VARIABLES ---
worker_vae = None
worker_rnn = None
worker_controller = None
worker_env = None

def preprocess(img):
    img = img[35:195]
    img = img[::2, ::2]
    img = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    img = cv2.resize(img, (64, 64))
    return img / 255.0

# --- WORKER INIT (SAME AS YOUR ORIGINAL) ---
def init_worker():
    global worker_vae, worker_rnn, worker_controller, worker_env
    
    # Load Models (VAE/RNN)
    worker_vae = VAE(latent_dim=LATENT_DIM).to(DEVICE)
    worker_vae.load_state_dict(torch.load("vae.pth", map_location=DEVICE))
    worker_vae.eval()
    
    worker_rnn = MDNRNN(latent_dim=LATENT_DIM, action_dim=ACTION_DIM, hidden_size=HIDDEN_SIZE).to(DEVICE)
    worker_rnn.load_state_dict(torch.load("rnn.pth", map_location=DEVICE))
    worker_rnn.eval()
    
    # Initialize Controller (Weights will be overwritten by Evaluate)
    worker_controller = Controller(LATENT_DIM, HIDDEN_SIZE, ACTION_DIM).to(DEVICE)
    
    # Create Environment
    try:
        worker_env = gym.make("SpaceInvadersNoFrameskip-v4")
    except:
        worker_env = gym.make("ALE/SpaceInvaders-v5")

# --- WORKER EVALUATION (SAME AS YOUR ORIGINAL) ---
def evaluate_candidate(weights):
    # Load weights into the local controller
    tensor_vector = torch.from_numpy(weights).float().to(DEVICE)
    torch_utils.vector_to_parameters(tensor_vector, worker_controller.parameters())
    
    # Play Game
    total_reward = 0
    obs, _ = worker_env.reset()
    obs, _, _, _, _ = worker_env.step(1) # Force fire
    
    hidden = (torch.zeros(1, 1, HIDDEN_SIZE).to(DEVICE),
              torch.zeros(1, 1, HIDDEN_SIZE).to(DEVICE))
    
    done = False
    steps = 0
    limit = 2000 # Increased limit for fine-tuning!

    while not done and steps < limit:
        steps += 1
        processed = preprocess(obs)
        frame = torch.from_numpy(processed).float().unsqueeze(0).unsqueeze(0).to(DEVICE)
        
        with torch.no_grad():
            mu, _ = worker_vae.encode(frame)
            z = mu 
        
        h_input = hidden[0].squeeze(0)
        action = worker_controller.get_action(z, h_input)
        
        action_one_hot = torch.zeros(1, 1, ACTION_DIM).to(DEVICE)
        if action < ACTION_DIM:
            action_one_hot[0, 0, action] = 1.0
            
        z_input = z.unsqueeze(0)
        with torch.no_grad():
            _, _, _, hidden = worker_rnn(z_input, action_one_hot, hidden)
        
        obs, reward, terminated, truncated, _ = worker_env.step(action)
        done = terminated or truncated
        total_reward += reward
        
    return total_reward

def train_finetune():
    num_workers = max(1, os.cpu_count() - 1)
    print(f"--- Starting FINE-TUNING on {num_workers} Cores ---")
    print(f"--- Loading Base Model: {LOAD_MODEL_PATH} ---")
    print(f"--- Sigma (Noise): {SIGMA_INIT} ---")

    # 1. Login & Init WandB
    wandb.login(key=WANDB_KEY)
    wandb.init(
        project=WANDB_PROJECT,
        name=WANDB_RUN_NAME,
        config={"type": "fine-tuning", "sigma": SIGMA_INIT}
    )

    # 2. LOAD THE 410.0 CONTROLLER
    if not os.path.exists(LOAD_MODEL_PATH):
        print(f"❌ ERROR: Could not find {LOAD_MODEL_PATH}")
        sys.exit(1)

    temp_controller = Controller(LATENT_DIM, HIDDEN_SIZE, ACTION_DIM).to(DEVICE)
    temp_controller.load_state_dict(torch.load(LOAD_MODEL_PATH, map_location=DEVICE))
    
    # Extract the winning weights to start CMA-ES
    initial_params = torch_utils.parameters_to_vector(temp_controller.parameters()).detach().cpu().numpy()
    print("✅ Base Model Loaded Successfully.")
    
    # 3. Initialize CMA-ES centered on your 410 weights
    es = cma.CMAEvolutionStrategy(initial_params, SIGMA_INIT, {
        'popsize': POPULATION_SIZE,
        'seed': 42,
        'maxiter': GENERATIONS,
    })
    
    best_global_reward = 410.0 # Start tracking from your record

    # 4. Start Multiprocessing Pool
    with multiprocessing.Pool(processes=num_workers, initializer=init_worker) as pool:
        
        for gen in range(GENERATIONS):
            solutions = es.ask()
            rewards = pool.map(evaluate_candidate, solutions)
            
            # Negate for minimization
            neg_rewards = [-r for r in rewards]
            es.tell(solutions, neg_rewards)
            
            # Stats
            current_best = max(rewards)
            current_mean = sum(rewards) / len(rewards)
            
            # Save only if improved
            if current_best > best_global_reward:
                best_global_reward = current_best
                print(f"Gen {gen+1}: 🚀 NEW RECORD! {current_best:.1f} (Was {best_global_reward})")
                
                # Save Model
                best_idx = np.argmax(rewards)
                best_weights = torch.from_numpy(solutions[best_idx]).float().to(DEVICE)
                torch_utils.vector_to_parameters(best_weights, temp_controller.parameters())
                torch.save(temp_controller.state_dict(), "finetuned_controller.pth")
            else:
                print(f"Gen {gen+1}: Best={current_best:.1f}, Mean={current_mean:.1f}")

            wandb.log({
                "ft_generation": gen + 1,
                "ft_best_reward": current_best,
                "ft_mean_reward": current_mean
            })

    print(f"Fine-Tuning Finished. Best Score: {best_global_reward}")
    wandb.finish()

if __name__ == "__main__":
    multiprocessing.freeze_support()
    train_finetune()