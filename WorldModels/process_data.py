import torch
import numpy as np
import os
from vae import VAE # Imports your VAE class

def process_data():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Processing on: {device}")

    # 1. Load the VAE and weights
    print("Loading VAE...")
    vae = VAE(latent_dim=32).to(device)
    try:
        vae.load_state_dict(torch.load("vae.pth", map_location=device))
        print("VAE weights loaded.")
    except FileNotFoundError:
        print("Error: 'vae.pth' not found. You must train the VAE first!")
        return

    # 2. Load the Raw Images
    print("Loading raw images...")
    try:
        raw_data = np.load("space_data.npz")
        images = raw_data['obs'] # Shape: (10000, 64, 64)
        actions = raw_data['action']
    except FileNotFoundError:
        print("Error: 'space_data.npz' not found.")
        return

    # 3. Convert Images to Latent Vectors (z)
    print("Encoding images to latent space (z)...")
    mu_list = []
    logvar_list = []
    
    vae.eval()
    with torch.no_grad():
        # Process in batches to avoid memory errors
        batch_size = 64
        total_samples = len(images)
        
        for i in range(0, total_samples, batch_size):
            # Prepare batch
            batch = images[i : i+batch_size]
            # Add channel dimension: (B, 64, 64) -> (B, 1, 64, 64)
            batch_tensor = torch.from_numpy(batch).float().unsqueeze(1).to(device)
            
            # Pass through VAE Encoder
            mu, logvar = vae.encode(batch_tensor)
            
            # Store results (move to CPU to save RAM)
            mu_list.append(mu.cpu().numpy())
            logvar_list.append(logvar.cpu().numpy())
            
            if i % 1000 == 0:
                print(f"Processed {i}/{total_samples}")

    # Concatenate all batches
    mu = np.concatenate(mu_list, axis=0)
    logvar = np.concatenate(logvar_list, axis=0)
    
    # 4. Save the new dataset
    # We save 'mu' and 'logvar' so the RNN can train on the distribution if needed,
    # but usually, we just use 'mu' or sample z for the simple version.
    # We also pass 'action' because the RNN needs to know what button was pressed.
    print(f"Saving 'series.npz'. Shape: {mu.shape}")
    np.savez_compressed("series.npz", mu=mu, logvar=logvar, action=actions)
    print("Done! Ready for RNN training.")

if __name__ == "__main__":
    process_data()