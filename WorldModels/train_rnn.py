import torch
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import numpy as np

# Import the MDNRNN class from the file 'rnn.py' you created earlier
from rnn import MDNRNN

def train_rnn():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training RNN on: {device}")

    # 1. Load the processed data (series.npz)
    print("Loading series data...")
    try:
        data = np.load("series.npz")
    except FileNotFoundError:
        print("Error: 'series.npz' not found. Run process_data.py first!")
        return

    # mu shape: (10000, 32)
    # action shape: (10000, ) or (10000, 1)
    mu_data = data['mu']
    action_data = data['action']

    # 2. Prepare Sequences for LSTM
    # The LSTM needs sequences (e.g., 100 frames in a row).
    # We will chop our 10,000 frames into sequences of length 50.
    seq_len = 50
    
    # Create sequences
    # We drop the last few frames to make it perfectly divisible
    num_sequences = len(mu_data) // seq_len
    
    # Reshape to (Batch, Seq_Len, Features)
    # mu: (200, 50, 32)
    mu_seq = mu_data[:num_sequences*seq_len].reshape(num_sequences, seq_len, 32)
    # action: (200, 50) -> expand to (200, 50, 4) for one-hot
    action_raw = action_data[:num_sequences*seq_len].reshape(num_sequences, seq_len)
    
    # Convert to One-Hot Encoding for actions (0, 1, 2, 3)
    # Breakout has 4 actions
    action_one_hot = np.zeros((num_sequences, seq_len, 4), dtype=np.float32)
    for i in range(num_sequences):
        for j in range(seq_len):
            a = int(action_raw[i, j])
            if a < 4: 
                action_one_hot[i, j, a] = 1.0
    
    # Convert to Tensors
    mu_tensor = torch.from_numpy(mu_seq).float().to(device)
    action_tensor = torch.from_numpy(action_one_hot).float().to(device)
    
    # Create Dataset
    # We want to predict the NEXT latent vector.
    # Input: z_t, action_t
    # Target: z_{t+1}
    
    # Input sequence: Frames 0 to 48
    input_z = mu_tensor[:, :-1, :] 
    input_a = action_tensor[:, :-1, :]
    
    # Target sequence: Frames 1 to 49
    target_z = mu_tensor[:, 1:, :]
    
    dataset = TensorDataset(input_z, input_a, target_z)
    dataloader = DataLoader(dataset, batch_size=16, shuffle=True)
    
    # 3. Initialize Model
    rnn = MDNRNN(latent_dim=32, action_dim=4, hidden_size=256, num_gaussians=5).to(device)
    optimizer = optim.Adam(rnn.parameters(), lr=1e-3)
    
    print("Starting RNN Training...")
    epochs = 20 
    
    rnn.train()
    for epoch in range(epochs):
        total_loss = 0
        for batch_z, batch_a, batch_target in dataloader:
            optimizer.zero_grad()
            
            # Initialize hidden state (None = 0)
            hidden = None
            
            # Forward pass
            pi, sigma, mu, _ = rnn(batch_z, batch_a, hidden)
            
            # Calculate Loss (MDN Loss)
            loss = rnn.get_loss(pi, sigma, mu, batch_target)
            
            loss.backward()
            
            # Clip gradients to prevent explosion (common in RNNs)
            torch.nn.utils.clip_grad_norm_(rnn.parameters(), 1.0)
            
            optimizer.step()
            total_loss += loss.item()
            
        print(f"Epoch {epoch+1}/{epochs}, Loss: {total_loss / len(dataloader):.4f}")

    # 4. Save Model
    torch.save(rnn.state_dict(), "rnn.pth")
    print("Model saved to 'rnn.pth'")

if __name__ == "__main__":
    train_rnn()