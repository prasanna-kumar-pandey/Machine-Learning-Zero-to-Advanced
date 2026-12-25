# Day 086 · PyTorch Fundamentals: Tensors and Autograd — Linear regression trained with autograd
# Run: python example_3.py

import torch

torch.manual_seed(0)
X = torch.rand(200, 1) * 10
y = 3.5 * X.squeeze() + 7 + torch.randn(200)
w = torch.zeros(1, requires_grad=True); b = torch.zeros(1, requires_grad=True)
opt = torch.optim.SGD([w, b], lr=0.01)
for epoch in range(2000):
    loss = ((X.squeeze() * w + b - y) ** 2).mean()
    opt.zero_grad(); loss.backward(); opt.step()
    if epoch % 500 == 0:
        print(f"epoch {epoch}: loss={loss.item():.3f} w={w.item():.3f} b={b.item():.3f}")
print("learned:", round(w.item(), 3), round(b.item(), 3), "(the truth is 3.5, 7)")
