import torch
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
import cv2

# --- IMPORT YOUR EXISTING MODEL ---
from vae import VAE  # This looks for class VAE inside vae.py

def loss_function(recon_x, x, mu, logvar):
    # Binary Cross Entropy (Reconstruction Loss)
    BCE = F.binary_cross_entropy(recon_x, x, reduction='sum')
    
    # KL Divergence (Regularization)
    KLD = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
    
    return BCE + KLD

def train():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on: {device}")

    # 1. Load Data
    print("Loading data...")
    # Load the file you created in step 1
    data = np.load("space_data.npz")['obs'] 
    
    # Convert numpy -> torch tensor -> add channel dim (N, 1, 64, 64) -> move to GPU
    data_tensor = torch.from_numpy(data).float().unsqueeze(1).to(device)
    
    # Create Batches
    dataset = TensorDataset(data_tensor)
    dataloader = DataLoader(dataset, batch_size=32, shuffle=True)
    
    # 2. Initialize Model
    vae = VAE(latent_dim=32).to(device)
    optimizer = optim.Adam(vae.parameters(), lr=1e-3)

    print("Starting VAE Training...")
    epochs = 20 
    
    # 3. Training Loop
    vae.train()
    for epoch in range(epochs):
        total_loss = 0
        for batch in dataloader:
            inputs = batch[0]
            optimizer.zero_grad()
            
            # Forward pass
            recon_batch, mu, logvar = vae(inputs)
            
            # Loss & Backprop
            loss = loss_function(recon_batch, inputs, mu, logvar)
            loss.backward()
            total_loss += loss.item()
            optimizer.step()
            
        print(f"Epoch {epoch+1}/{epochs}, Loss: {total_loss / len(dataloader.dataset):.2f}")

    # 4. Save the trained model
    torch.save(vae.state_dict(), "vae.pth")
    print("Model saved to 'vae.pth'")

    # 5. Verify it worked (Generate an image for your report)
    print("Generating sample reconstruction...")
    vae.eval()
    with torch.no_grad():
        # Take first 8 images from data
        sample = data_tensor[:8] 
        recon, _, _ = vae(sample)
        
        # Convert back to numpy for saving
        orig_imgs = sample.cpu().numpy().squeeze()
        recon_imgs = recon.cpu().numpy().squeeze()
        
        # Stitch side-by-side
        top_row = np.hstack(orig_imgs)
        bot_row = np.hstack(recon_imgs)
        comparison = np.vstack([top_row, bot_row])
        
        # Save image (multiply by 255 because data was 0-1)
        cv2.imwrite("reconstruction_sample.png", comparison * 255)
        print("Saved 'reconstruction_sample.png'. Check it to see if the VAE learned!")

if __name__ == "__main__":
    train()