# Day 088 · Convolutional Neural Networks (CNNs) — Inside a CNN: shapes, feature maps and a residual block
# Run: python example_3.py

import torch
import torch.nn as nn

x = torch.randn(1, 3, 32, 32)
for layer in [nn.Conv2d(3, 8, 3), nn.Conv2d(3, 8, 3, padding=1), nn.Conv2d(3, 8, 3, stride=2, padding=1), nn.MaxPool2d(2)]:
    out = layer(x if not isinstance(layer, nn.MaxPool2d) else torch.randn(1, 8, 32, 32))
    print(f"{str(layer):<70} -> {tuple(out.shape)}")

class ResidualBlock(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.body = nn.Sequential(nn.Conv2d(c, c, 3, padding=1), nn.BatchNorm2d(c), nn.ReLU(), nn.Conv2d(c, c, 3, padding=1), nn.BatchNorm2d(c))
    def forward(self, x):
        return torch.relu(x + self.body(x))          # skip connection: gradients flow straight through

block = ResidualBlock(8)
print("residual block keeps the shape:", tuple(block(torch.randn(2, 8, 16, 16)).shape), "| params:", sum(p.numel() for p in block.parameters()))
