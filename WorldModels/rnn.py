import torch
import torch.nn as nn
import torch.nn.functional as F

class MDNRNN(nn.Module):
    def __init__(self, latent_dim=32, action_dim=4, hidden_size=256, num_gaussians=5):
        super(MDNRNN, self).__init__()
        
        self.latent_dim = latent_dim
        self.hidden_size = hidden_size
        self.num_gaussians = num_gaussians
        
        # 1. LSTM Layer (The Memory)
        # Input: Current Latent Vector (32) + Action (1)
        # Note: In PyTorch, we usually embed the action or just concat it.
        # Here we assume Action is One-Hot encoded, so size is 4 (Up, Down, Left, Right etc)
        # But Breakout actions are just integers 0-3. We will handle formatting in training.
        
        self.lstm = nn.LSTM(latent_dim + action_dim, hidden_size, batch_first=True)
        
        # 2. MDN Output Layers (The Prediction)
        # We need to predict 3 things for the probability distribution:
        # Pi: The probability of each Gaussian (Which bump?)
        # Sigma: The width of each Gaussian (How uncertain?)
        # Mu: The center of each Gaussian (Where is the ball?)
        
        self.fc_pi = nn.Linear(hidden_size, num_gaussians * latent_dim)
        self.fc_sigma = nn.Linear(hidden_size, num_gaussians * latent_dim)
        self.fc_mu = nn.Linear(hidden_size, num_gaussians * latent_dim)

    def forward(self, z, action, hidden=None):
        # z shape: (Batch, Sequence_Length, 32)
        # action shape: (Batch, Sequence_Length, 4)
        
        # Concatenate Z and Action
        combined_input = torch.cat([z, action], dim=2)
        
        # Pass through LSTM
        # output shape: (Batch, Seq_Len, Hidden_Size)
        output, next_hidden = self.lstm(combined_input, hidden)
        
        # Calculate MDN parameters
        # We reshape to separate the different Gaussians
        batch_size, seq_len, _ = output.shape
        
        pi = self.fc_pi(output)
        pi = pi.view(batch_size, seq_len, self.num_gaussians, self.latent_dim)
        pi = F.softmax(pi, dim=2) # Probabilities must sum to 1
        
        sigma = self.fc_sigma(output)
        sigma = sigma.view(batch_size, seq_len, self.num_gaussians, self.latent_dim)
        sigma = torch.exp(sigma) # Standard deviation must be positive
        
        mu = self.fc_mu(output)
        mu = mu.view(batch_size, seq_len, self.num_gaussians, self.latent_dim)
        
        return pi, sigma, mu, next_hidden

    def get_loss(self, pi, sigma, mu, target_z):
        # Negative Log Likelihood Loss for MDN
        # This calculates: "How likely is the real next frame (target_z) given our prediction?"
        
        # target_z shape: (Batch, Seq, 32) -> Needs to match (Batch, Seq, Gaussians, 32)
        target = target_z.unsqueeze(2).expand_as(mu)
        
        # Probability Density Function of Normal Distribution
        # Formula: (1 / (sigma * sqrt(2pi))) * exp(-0.5 * ((x - mu) / sigma)^2)
        probs = (1.0 / (sigma * 2.5066)) * torch.exp(-0.5 * ((target - mu) / sigma) ** 2)
        
        # Multiply by the mixing coefficient (pi)
        weighted_probs = probs * pi
        
        # Sum across the Gaussians (dim 2)
        sum_probs = torch.sum(weighted_probs, dim=2)
        
        # Log and Negative (for minimization)
        # Add epsilon 1e-6 to prevent log(0)
        nll = -torch.log(sum_probs + 1e-6)
        
        return torch.mean(nll)