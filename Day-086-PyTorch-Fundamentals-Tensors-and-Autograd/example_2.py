# Day 086 · PyTorch Fundamentals: Tensors and Autograd — Autograd computes gradients for you
# Run: python example_2.py

import torch

x = torch.tensor(2.0, requires_grad=True)
y = x ** 3 + 2 * torch.sin(x)
y.backward()
print("dy/dx at x=2:", x.grad.item(), "| by hand: 3x² + 2cos(x) =", (3 * 4 + 2 * torch.cos(torch.tensor(2.0))).item())

w = torch.randn(3, requires_grad=True); b = torch.zeros(1, requires_grad=True)
X = torch.randn(10, 3); target = torch.randn(10)
loss = ((X @ w + b - target) ** 2).mean()
loss.backward()
print("dL/dw:", w.grad, "\ndL/db:", b.grad)
w.grad.zero_()
with torch.no_grad():
    print("inside no_grad, requires_grad =", (X @ w).requires_grad)
