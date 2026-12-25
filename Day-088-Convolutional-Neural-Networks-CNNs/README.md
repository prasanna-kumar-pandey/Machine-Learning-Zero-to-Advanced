# Day 088 · Convolutional Neural Networks (CNNs)

_Deep Learning_

## Why convolutions for images?
A fully connected layer on a 224×224×3 image would need **150k weights per neuron**. A convolution slides a **small filter** (3×3) over the image:
- **Weight sharing**: the same filter is used everywhere, so there are few parameters.
- **Local patterns**: edges → textures → parts → objects as you go deeper.
- **Translation equivariance**: a cat is detected wherever it appears.

## Building blocks
| Layer | Role |
|-------|------|
| `Conv2d(in, out, kernel, stride, padding)` | feature detectors |
| ReLU | non-linearity |
| `MaxPool2d(2)` | downsamples; adds small shift invariance |
| BatchNorm2d | stable training |
| Flatten + Linear | the classifier head |
| Global average pooling | replaces large dense layers |

Output size: `(W − K + 2P)/S + 1`.

## Famous architectures
LeNet → AlexNet → VGG → **ResNet** (skip connections) → EfficientNet → Vision Transformers.

## Examples

### Example 1: A convolution from scratch: edge detection  ([`example_1.py`](example_1.py))

```python
import numpy as np

def conv2d(img, kernel):
    kh, kw = kernel.shape
    out = np.zeros((img.shape[0] - kh + 1, img.shape[1] - kw + 1))
    for i in range(out.shape[0]):
        for j in range(out.shape[1]):
            out[i, j] = (img[i:i + kh, j:j + kw] * kernel).sum()
    return out

img = np.zeros((8, 8)); img[:, 4:] = 1                      # a vertical edge
vertical = np.array([[1, 0, -1], [1, 0, -1], [1, 0, -1]])
horizontal = vertical.T
print("image:\n", img.astype(int))
print("vertical-edge filter output:\n", conv2d(img, vertical).astype(int))
print("horizontal-edge filter output (nothing found):\n", conv2d(img, horizontal).astype(int))
pool = conv2d(img, vertical)[:6, :6].reshape(3, 2, 3, 2).max(axis=(1, 3))
print("after 2x2 max pooling:\n", pool.astype(int))
```

### Example 2: A CNN on digit images in PyTorch  ([`example_2.py`](example_2.py))

```python
import torch
import torch.nn as nn
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

torch.manual_seed(0)
X, y = load_digits(return_X_y=True)
X = torch.tensor(X / 16.0, dtype=torch.float32).reshape(-1, 1, 8, 8)    # (N, channels, H, W)
y = torch.tensor(y)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, random_state=0)

cnn = nn.Sequential(
    nn.Conv2d(1, 16, 3, padding=1), nn.BatchNorm2d(16), nn.ReLU(),     # 16 x 8 x 8
    nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),        # 32 x 4 x 4
    nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d(1), # 64 x 1 x 1
    nn.Flatten(), nn.Linear(64, 10))
print("parameters:", sum(p.numel() for p in cnn.parameters()))
opt = torch.optim.Adam(cnn.parameters(), lr=3e-3)
for epoch in range(1, 16):
    cnn.train()
    for idx in torch.randperm(len(X_tr)).split(64):
        opt.zero_grad(); nn.functional.cross_entropy(cnn(X_tr[idx]), y_tr[idx]).backward(); opt.step()
    if epoch % 5 == 0:
        cnn.eval()
        with torch.no_grad():
            print(f"epoch {epoch}: test accuracy = {(cnn(X_te).argmax(1) == y_te).float().mean():.4f}")
```

### Example 3: Inside a CNN: shapes, feature maps and a residual block  ([`example_3.py`](example_3.py))

```python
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
```

## Practice

1. Train the CNN on MNIST (`torchvision.datasets.MNIST`) and aim for 99%.
2. Visualise the 16 learned filters of the first conv layer.
3. Add data augmentation with `torchvision.transforms` (RandomRotation, RandomAffine).

---

[⬅ Day 087](../Day-087-PyTorch-Building-and-Training-a-Neural-Network/README.md) · [🏠 Home](../README.md) · [Day 089 ➡](../Day-089-Recurrent-Neural-Networks-and-LSTMs-for-Sequences/README.md)
