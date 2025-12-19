# -*- coding: utf-8 -*-
"""
Created on Fri Dec 19 17:34:19 2025

@author: taske
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
import numpy as np
from torch.utils.data import TensorDataset, DataLoader

# Set random seed for reproducibility
torch.manual_seed(420)
np.random.seed(420)

print("=" * 60)
print("SESSION 12: VARIATIONAL AUTOENCODERS")
print("Let's build an AI that can dream up new images!")
print("=" * 60)

# ============================================================================
# PART 1: CREATE SIMPLE DATASET (Same as Session 11)
# ============================================================================

def create_shape_dataset(n_samples=1000, img_size=32):
    """Create simple circles and squares for training"""
    images = []
    
    for _ in range(n_samples):
        img = np.zeros((img_size, img_size))
        shape_type = np.random.choice(['circle', 'square'])
        
        # Random size and position
        size = np.random.randint(8, 16)
        x = np.random.randint(size, img_size - size)
        y = np.random.randint(size, img_size - size)
        
        if shape_type == 'circle':
            yy, xx = np.ogrid[:img_size, :img_size]
            circle = (xx - x)**2 + (yy - y)**2 <= size**2
            img[circle] = 1.0
        else:  # square
            img[y-size:y+size, x-size:x+size] = 1.0
        
        images.append(img)
    
    return torch.FloatTensor(images).unsqueeze(1)  # Add channel dimension

print("\n📦 Creating dataset...")
train_data = create_shape_dataset(n_samples=800)
test_data = create_shape_dataset(n_samples=200)
print(f"   Training samples: {len(train_data)}")
print(f"   Test samples: {len(test_data)}")
print(f"   Image shape: {train_data[0].shape}")

# ============================================================================
# PART 2: THE VAE MODEL - THE STAR OF TODAY!
# ============================================================================

class VariationalAutoencoder(nn.Module):
    """
    VAE: The autoencoder that can DREAM!
    
    Key difference from regular autoencoder:
    - Encoder outputs TWO things: mean (mu) and log_variance
    - We SAMPLE from these to get our latent code
    - This sampling lets us generate NEW images!
    """
    
    def __init__(self, latent_dim=8):
        super().__init__()
        self.latent_dim = latent_dim
        
        # ENCODER: Image → Mean and Variance
        # (Notice: same structure as Session 11, but splits at the end!)
        self.enc_conv1 = nn.Conv2d(1, 16, kernel_size=3, stride=2, padding=1)  # 32→16
        self.enc_conv2 = nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1) # 16→8
        self.enc_conv3 = nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1) # 8→4
        
        # NEW: Two separate outputs!
        self.fc_mu = nn.Linear(64 * 4 * 4, latent_dim)      # Mean
        self.fc_logvar = nn.Linear(64 * 4 * 4, latent_dim)  # Log variance
        
        # DECODER: Latent code → Image
        self.fc_decode = nn.Linear(latent_dim, 64 * 4 * 4)
        self.dec_conv1 = nn.ConvTranspose2d(64, 32, kernel_size=3, stride=2, padding=1, output_padding=1)
        self.dec_conv2 = nn.ConvTranspose2d(32, 16, kernel_size=3, stride=2, padding=1, output_padding=1)
        self.dec_conv3 = nn.ConvTranspose2d(16, 1, kernel_size=3, stride=2, padding=1, output_padding=1)
    
    def encode(self, x):
        """Encoder: Image → Mean and Log Variance"""
        h = F.relu(self.enc_conv1(x))
        h = F.relu(self.enc_conv2(h))
        h = F.relu(self.enc_conv3(h))
        h = h.view(h.size(0), -1)  # Flatten
        
        # Output TWO things!
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)
        
        return mu, logvar
    
    def reparameterize(self, mu, logvar):
        """
        THE REPARAMETERIZATION TRICK - The magic that makes VAEs work!
        
        We want: z ~ N(mu, sigma^2)
        But we can't backpropagate through random sampling!
        
        Solution: z = mu + sigma * epsilon
        where epsilon ~ N(0, 1) is just random noise
        
        Now gradients can flow through mu and sigma!
        """
        std = torch.exp(0.5 * logvar)  # Convert log variance to standard deviation
        epsilon = torch.randn_like(std)  # Random noise from N(0,1)
        z = mu + std * epsilon  # The reparameterization trick!
        return z
    
    def decode(self, z):
        """Decoder: Latent code → Image"""
        h = F.relu(self.fc_decode(z))
        h = h.view(h.size(0), 64, 4, 4)  # Reshape for convolutions
        h = F.relu(self.dec_conv1(h))
        h = F.relu(self.dec_conv2(h))
        h = torch.sigmoid(self.dec_conv3(h))  # Output between 0 and 1
        return h
    
    def forward(self, x):
        """Full forward pass: encode → sample → decode"""
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        reconstruction = self.decode(z)
        return reconstruction, mu, logvar
    
    def generate(self, num_samples=1):
        """Generate NEW images from random noise!"""
        # Sample random latent codes from N(0, 1)
        z = torch.randn(num_samples, self.latent_dim)
        with torch.no_grad():
            generated = self.decode(z)
        return generated

print("\n🧠 Building the VAE...")
vae = VariationalAutoencoder(latent_dim=8)
print(f"   Model parameters: {sum(p.numel() for p in vae.parameters()):,}")
print(f"   Latent dimension: {vae.latent_dim}")

# ============================================================================
# PART 3: THE VAE LOSS FUNCTION - TWO PARTS!
# ============================================================================

def vae_loss(reconstruction, original, mu, logvar, beta=1.0):
    """
    VAE Loss = Reconstruction Loss + KL Divergence Loss
    
    Part 1: Reconstruction Loss
    - How well can we rebuild the image?
    - Just like regular autoencoder (MSE)
    
    Part 2: KL Divergence Loss
    - How close is our latent space to N(0,1)?
    - This is what lets us generate new samples!
    - Formula: -0.5 * sum(1 + log(sigma^2) - mu^2 - sigma^2)
    
    Beta: controls the balance between the two losses
    """
    # Part 1: Reconstruction loss (MSE)
    recon_loss = F.mse_loss(reconstruction, original, reduction='sum')
    
    # Part 2: KL Divergence loss
    # This formula comes from math, but you don't need to derive it!
    kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
    
    # Combine them
    total_loss = recon_loss + beta * kl_loss
    
    return total_loss, recon_loss, kl_loss

print("\n📊 Loss Function Explained:")
print("   Total Loss = Reconstruction Loss + β × KL Loss")
print("   ")
print("   Reconstruction: Makes output look like input")
print("   KL Divergence: Makes latent space nice and smooth")
print("   β (beta): Controls the balance (we'll use β=1.0)")

# ============================================================================
# PART 4: TRAINING LOOP
# ============================================================================

def train_vae(model, train_data, epochs=20, batch_size=32, lr=0.001, beta=1.0):
    """Train the VAE and track both losses"""
    
    train_loader = DataLoader(
        TensorDataset(train_data, train_data),
        batch_size=batch_size,
        shuffle=True
    )
    
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    
    history = {
        'total_loss': [],
        'recon_loss': [],
        'kl_loss': []
    }
    
    print("\n🚀 Training VAE...")
    for epoch in range(epochs):
        model.train()
        epoch_total = 0
        epoch_recon = 0
        epoch_kl = 0
        
        for batch_x, _ in train_loader:
            optimizer.zero_grad()
            
            # Forward pass
            reconstruction, mu, logvar = model(batch_x)
            
            # Calculate loss
            total_loss, recon_loss, kl_loss = vae_loss(
                reconstruction, batch_x, mu, logvar, beta=beta
            )
            
            # Backward pass
            total_loss.backward()
            optimizer.step()
            
            epoch_total += total_loss.item()
            epoch_recon += recon_loss.item()
            epoch_kl += kl_loss.item()
        
        # Average losses
        epoch_total /= len(train_data)
        epoch_recon /= len(train_data)
        epoch_kl /= len(train_data)
        
        history['total_loss'].append(epoch_total)
        history['recon_loss'].append(epoch_recon)
        history['kl_loss'].append(epoch_kl)
        
        if (epoch + 1) % 5 == 0:
            print(f"   Epoch {epoch+1:2d}: Total={epoch_total:.3f} | "
                  f"Recon={epoch_recon:.3f} | KL={epoch_kl:.3f}")
    
    return history

# Train the model!
history = train_vae(vae, train_data, epochs=50, beta=1.0)

# ============================================================================
# PART 5: VISUALIZE RESULTS
# ============================================================================

print("\n📈 Creating visualizations...")

# Plot 1: Training losses
fig, axes = plt.subplots(1, 2, figsize=(12, 4))

axes[0].plot(history['total_loss'], label='Total Loss', linewidth=2)
axes[0].set_xlabel('Epoch')
axes[0].set_ylabel('Loss')
axes[0].set_title('Total VAE Loss')
axes[0].legend()
axes[0].grid(True, alpha=0.3)

axes[1].plot(history['recon_loss'], label='Reconstruction', linewidth=2)
axes[1].plot(history['kl_loss'], label='KL Divergence', linewidth=2)
axes[1].set_xlabel('Epoch')
axes[1].set_ylabel('Loss')
axes[1].set_title('Loss Components')
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('vae_training_losses.png', dpi=150, bbox_inches='tight')
print("   ✓ Saved: vae_training_losses.png")

# Plot 2: Reconstruction comparison
vae.eval()
with torch.no_grad():
    test_samples = test_data[:8]
    reconstructed, _, _ = vae(test_samples)

fig, axes = plt.subplots(2, 8, figsize=(16, 4))
for i in range(8):
    axes[0, i].imshow(test_samples[i, 0], cmap='gray')
    axes[0, i].axis('off')
    if i == 0:
        axes[0, i].set_title('Original', fontsize=10)
    
    axes[1, i].imshow(reconstructed[i, 0], cmap='gray')
    axes[1, i].axis('off')
    if i == 0:
        axes[1, i].set_title('Reconstructed', fontsize=10)

plt.tight_layout()
plt.savefig('vae_reconstructions.png', dpi=150, bbox_inches='tight')
print("   ✓ Saved: vae_reconstructions.png")

# Plot 3: GENERATED IMAGES - The cool part!
print("\n✨ Generating brand new images from random noise...")
generated = vae.generate(num_samples=16)

fig, axes = plt.subplots(2, 8, figsize=(16, 4))
fig.suptitle('GENERATED IMAGES (Never Seen Before!)', fontsize=14, fontweight='bold')
for i in range(16):
    row = i // 8
    col = i % 8
    axes[row, col].imshow(generated[i, 0], cmap='gray')
    axes[row, col].axis('off')

plt.tight_layout()
plt.savefig('vae_generated_images.png', dpi=150, bbox_inches='tight')
print("   ✓ Saved: vae_generated_images.png")

# Plot 4: Latent space interpolation
print("\n🌈 Creating smooth transitions between images...")
with torch.no_grad():
    # Get two different images
    img1, img2 = test_data[0:1], test_data[10:11]
    
    # Encode them
    mu1, _ = vae.encode(img1)
    mu2, _ = vae.encode(img2)
    
    # Interpolate between them
    steps = 8
    interpolations = []
    for alpha in np.linspace(0, 1, steps):
        z_interp = (1 - alpha) * mu1 + alpha * mu2
        img_interp = vae.decode(z_interp)
        interpolations.append(img_interp[0, 0])
    
    # Visualize
    fig, axes = plt.subplots(1, steps, figsize=(16, 2))
    fig.suptitle('Smooth Morphing Between Two Images', fontsize=12, fontweight='bold')
    for i, img in enumerate(interpolations):
        axes[i].imshow(img, cmap='gray')
        axes[i].axis('off')
    
    plt.tight_layout()
    plt.savefig('vae_interpolation.png', dpi=150, bbox_inches='tight')
    print("   ✓ Saved: vae_interpolation.png")

# ============================================================================
# SUMMARY
# ============================================================================

print("\n" + "=" * 60)
print("🎉 GUIDED EXAMPLE COMPLETE!")
print("=" * 60)
print("\nWhat we built:")
print("  ✓ A VAE that encodes images as distributions (mu, sigma)")
print("  ✓ The reparameterization trick for sampling")
print("  ✓ A combined loss function (reconstruction + KL)")
print("  ✓ Generated brand new images from random noise!")
print("  ✓ Smooth interpolation between different images")
print("\nKey takeaway:")
print("  VAEs learn a SMOOTH latent space where we can:")
print("  • Generate new samples")
print("  • Interpolate between points")
print("  • Control image features")
print("\nNow it's YOUR turn to build one! 🚀")
print("=" * 60)