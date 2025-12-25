import torch
import torch.nn as nn
import numpy as np

class Controller(nn.Module):
    def __init__(self, latent_dim=32, hidden_size=256, action_dim=4):
        super(Controller, self).__init__()
        # Input: Vision (32) + Memory (256) = 288
        # Output: Action probabilities (4)
        self.fc = nn.Linear(latent_dim + hidden_size, action_dim)

    def forward(self, z, h):
        # Combine Vision (z) and Memory (h)
        inp = torch.cat([z, h], dim=1)
        return self.fc(inp)
    
    def get_action(self, z, h):
        with torch.no_grad():
            output = self.forward(z, h)
            # Usually we take the max action
            return torch.argmax(output).item()