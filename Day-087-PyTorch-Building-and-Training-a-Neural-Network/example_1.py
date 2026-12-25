# Day 087 · PyTorch: Building and Training a Neural Network — A complete classification pipeline on digits
# Run: python example_1.py

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

torch.manual_seed(0)
X, y = load_digits(return_X_y=True)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, stratify=y, random_state=0)
sc = StandardScaler().fit(X_tr)
to_ds = lambda X, y: TensorDataset(torch.tensor(sc.transform(X), dtype=torch.float32), torch.tensor(y))
train_dl = DataLoader(to_ds(X_tr, y_tr), batch_size=64, shuffle=True)
test_dl = DataLoader(to_ds(X_te, y_te), batch_size=256)

class DigitNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(64, 128), nn.ReLU(), nn.Dropout(0.2), nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 10))
    def forward(self, x):
        return self.net(x)

model, loss_fn = DigitNet(), nn.CrossEntropyLoss()
opt = torch.optim.Adam(model.parameters(), lr=1e-3)
for epoch in range(1, 21):
    model.train(); total = 0
    for xb, yb in train_dl:
        opt.zero_grad(); loss = loss_fn(model(xb), yb); loss.backward(); opt.step(); total += loss.item() * len(xb)
    if epoch % 5 == 0:
        model.eval(); correct = 0
        with torch.no_grad():
            for xb, yb in test_dl:
                correct += (model(xb).argmax(1) == yb).sum().item()
        print(f"epoch {epoch}: train loss={total / len(train_dl.dataset):.4f} test accuracy={correct / len(test_dl.dataset):.4f}")
