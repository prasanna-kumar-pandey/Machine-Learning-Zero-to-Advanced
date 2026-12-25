# Day 086 · PyTorch Fundamentals: Tensors and Autograd

_Deep Learning_

## Tensors
They're like NumPy arrays, but they can run on a **GPU** and track gradients.
```python
x = torch.tensor([[1., 2.], [3., 4.]])
x.shape, x.dtype, x.device
x.to("cuda")              # if a GPU is available
torch.from_numpy(arr)      # shares memory with the NumPy array
x.numpy()
```
## Autograd: automatic differentiation
```python
w = torch.tensor(2.0, requires_grad=True)
loss = (w * 3 - 1) ** 2
loss.backward()            # fills in w.grad
```
- Every operation builds a **computation graph**, and `backward()` applies the chain rule automatically.
- Gradients **accumulate**, so call `optimizer.zero_grad()` before each step.
- Use `torch.no_grad()` / `torch.inference_mode()` for evaluation (faster and uses less memory).
- `.detach()` cuts a tensor off from the graph.

## The PyTorch workflow
Data → `Dataset`/`DataLoader` → model (`nn.Module`) → loss → optimizer → training loop → evaluation → `torch.save(model.state_dict())`

## Examples

### Example 1: Tensor basics  ([`example_1.py`](example_1.py))

```python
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
```

### Example 2: Autograd computes gradients for you  ([`example_2.py`](example_2.py))

```python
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
```

### Example 3: Linear regression trained with autograd  ([`example_3.py`](example_3.py))

```python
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
```

## Practice

1. Compute the gradient of the sigmoid with autograd and compare it with σ(1 − σ).
2. Find the minimum of f(x, y) = (x − 3)² + (y + 1)² using autograd + SGD.
3. Time a 2000×2000 matrix multiplication in NumPy vs PyTorch (on a GPU, if you have one).

---

[⬅ Day 085](../Day-085-Regularization-in-Deep-Learning/README.md) · [🏠 Home](../README.md) · [Day 087 ➡](../Day-087-PyTorch-Building-and-Training-a-Neural-Network/README.md)
