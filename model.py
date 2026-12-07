"""A small residual CNN (DnCNN-style) that predicts the noise, not the image."""
import torch
import torch.nn as nn


class DenoiseCNN(nn.Module):
    def __init__(self, channels=3, width=32, depth=6):
        super().__init__()
        layers = [nn.Conv2d(channels, width, 3, padding=1), nn.ReLU(inplace=True)]
        for _ in range(depth - 2):
            layers += [nn.Conv2d(width, width, 3, padding=1), nn.ReLU(inplace=True)]
        layers += [nn.Conv2d(width, channels, 3, padding=1)]
        self.body = nn.Sequential(*layers)

    def forward(self, x):
        """x is the noisy image; returns the denoised image."""
        return torch.clamp(x - self.body(x), 0.0, 1.0)

    def predict_noise(self, x):
        return self.body(x)
