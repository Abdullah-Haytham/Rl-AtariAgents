import torch
import torch.nn as nn
import torch.nn.functional as F

class VAE(nn.Module):
    def __init__(self, latent_dim=32):
        super(VAE, self).__init__()
        
        # --- ENCODER ---
        # Input: (1, 64, 64)
        # Formula for size: (Input - Kernel + 2*Padding) / Stride + 1
        # We use Kernel=4, Stride=2, Padding=1 to ensure exact halving.
        
        self.enc_conv1 = nn.Conv2d(1, 32, kernel_size=4, stride=2, padding=1)  # 64 -> 32
        self.enc_conv2 = nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1) # 32 -> 16
        self.enc_conv3 = nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1)# 16 -> 8
        self.enc_conv4 = nn.Conv2d(128, 256, kernel_size=4, stride=2, padding=1)# 8 -> 4
        
        # Flatten size: 256 channels * 4 * 4 = 4096
        self.fc_mu = nn.Linear(256 * 4 * 4, latent_dim)
        self.fc_logvar = nn.Linear(256 * 4 * 4, latent_dim)

        # --- DECODER ---
        self.dec_fc = nn.Linear(latent_dim, 256 * 4 * 4)
        
        # Formula for Transpose: (Input-1)*Stride - 2*Padding + Kernel
        # We use Kernel=4, Stride=2, Padding=1 to ensure exact doubling.
        
        self.dec_conv1 = nn.ConvTranspose2d(256, 128, kernel_size=4, stride=2, padding=1) # 4 -> 8
        self.dec_conv2 = nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1)  # 8 -> 16
        self.dec_conv3 = nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1)   # 16 -> 32
        self.dec_conv4 = nn.ConvTranspose2d(32, 1, kernel_size=4, stride=2, padding=1)    # 32 -> 64

    def encode(self, x):
        h = F.relu(self.enc_conv1(x))
        h = F.relu(self.enc_conv2(h))
        h = F.relu(self.enc_conv3(h))
        h = F.relu(self.enc_conv4(h))
        h = h.reshape(h.size(0), -1) # Flatten
        return self.fc_mu(h), self.fc_logvar(h)

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5*logvar)
        eps = torch.randn_like(std)
        return mu + eps*std

    def decode(self, z):
        h = self.dec_fc(z)
        h = h.reshape(h.size(0), 256, 4, 4) # Unflatten to (Batch, 256, 4, 4)
        h = F.relu(self.dec_conv1(h))
        h = F.relu(self.dec_conv2(h))
        h = F.relu(self.dec_conv3(h))
        return torch.sigmoid(self.dec_conv4(h)) # Output (Batch, 1, 64, 64)

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        return self.decode(z), mu, logvar