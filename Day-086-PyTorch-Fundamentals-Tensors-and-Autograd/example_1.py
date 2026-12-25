# Day 086 · PyTorch Fundamentals: Tensors and Autograd — Tensor basics
# Run: python example_1.py

import numpy as np
import torch

a = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
b = torch.ones(2, 2)
print(a + b, a @ b, a * b, sep="\n")
print("shape:", a.shape, "dtype:", a.dtype, "device:", a.device)
print("reshape:", torch.arange(12).reshape(3, 4).shape, "| unsqueeze:", a.unsqueeze(0).shape, "| permute:", torch.zeros(2, 3, 4).permute(2, 0, 1).shape)
arr = np.array([1.0, 2.0]); t = torch.from_numpy(arr); arr[0] = 99
print("from_numpy shares memory:", t)
print("GPU available:", torch.cuda.is_available(), "| Apple MPS:", torch.backends.mps.is_available())
device = "cuda" if torch.cuda.is_available() else "cpu"
print("using:", device, torch.randn(2, 3, device=device).device)
