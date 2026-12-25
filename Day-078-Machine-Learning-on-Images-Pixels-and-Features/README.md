# Day 078 · Machine Learning on Images: Pixels and Features

_Special Topics_

## Images are arrays
- A grayscale image is an `(H, W)` array. A colour image is `(H, W, 3)` (RGB). Values are 0–255, often scaled to [0, 1].
- **Flattening** an image gives a long vector (28 × 28 = 784 features), which classic ML can use directly.

## Classic feature extraction (before deep learning)
| Feature | Captures |
|---------|----------|
| Raw pixels | everything, but sensitive to shifts |
| Colour histograms | the colour distribution |
| Edges (Sobel, Canny) | shape outlines |
| **HOG** (histogram of oriented gradients) | local shape; was the standard for pedestrian detection |
| LBP | texture |
| SIFT / ORB | keypoints that survive scaling and rotation |

## Data augmentation
Flip, rotate, shift, zoom and change the brightness to get "more" data and make models robust.

**Today, CNNs learn these features automatically** (see the deep learning phase). But understanding pixels and features is the foundation.

## Examples

### Example 1: Digits: raw pixels with classic ML  ([`example_1.py`](example_1.py))

```python
import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC

digits = load_digits()
print("image shape:", digits.images[0].shape, "| flattened:", digits.data[0].shape, "| pixel range:", digits.data.min(), "-", digits.data.max())
X_tr, X_te, y_tr, y_te = train_test_split(digits.data / 16.0, digits.target, random_state=0)
clf = SVC(gamma=0.05, C=10).fit(X_tr, y_tr)
print("SVM on raw pixels accuracy:", round(clf.score(X_te, y_te), 4))
wrong = np.flatnonzero(clf.predict(X_te) != y_te)
print("misclassified examples (true -> predicted):", [(int(y_te[i]), int(clf.predict(X_te[i:i + 1])[0])) for i in wrong[:6]])
```

### Example 2: Edges and HOG-style features from scratch  ([`example_2.py`](example_2.py))

```python
import numpy as np
from scipy.ndimage import sobel
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score

images, y = load_digits(return_X_y=False).images, load_digits().target

def hog_features(img, cells=2, bins=6):
    gx, gy = sobel(img, axis=1), sobel(img, axis=0)
    mag, ang = np.hypot(gx, gy), np.mod(np.arctan2(gy, gx), np.pi)
    h, w = img.shape; ch, cw = h // cells, w // cells
    feats = []
    for i in range(cells):
        for j in range(cells):
            m = mag[i * ch:(i + 1) * ch, j * cw:(j + 1) * cw].ravel(); a = ang[i * ch:(i + 1) * ch, j * cw:(j + 1) * cw].ravel()
            hist, _ = np.histogram(a, bins=bins, range=(0, np.pi), weights=m)
            feats.extend(hist / (np.linalg.norm(hist) + 1e-6))
    return np.array(feats)

H = np.array([hog_features(im) for im in images])
print("HOG feature length:", H.shape[1], "(vs 64 raw pixels)")
print("logistic on raw pixels:", cross_val_score(LogisticRegression(max_iter=3000), images.reshape(len(images), -1), y, cv=5).mean().round(4))
print("logistic on HOG       :", cross_val_score(LogisticRegression(max_iter=3000), H, y, cv=5).mean().round(4))
print("logistic on both      :", cross_val_score(LogisticRegression(max_iter=3000), np.hstack([images.reshape(len(images), -1) / 16, H]), y, cv=5).mean().round(4))
```

### Example 3: Data augmentation makes a model robust to shifts  ([`example_3.py`](example_3.py))

```python
import numpy as np
from scipy.ndimage import shift, rotate
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier

images, y = load_digits().images, load_digits().target
X_tr, X_te, y_tr, y_te = train_test_split(images, y, random_state=0)
rng = np.random.default_rng(0)
X_te_shifted = np.array([shift(im, (rng.integers(-1, 2), rng.integers(-1, 2)), mode="constant") for im in X_te])
aug = [X_tr] + [np.array([shift(im, (dy, dx), mode="constant") for im in X_tr]) for dy, dx in [(0, 1), (0, -1), (1, 0), (-1, 0)]]
aug.append(np.array([rotate(im, 10, reshape=False) for im in X_tr]))
X_aug, y_aug = np.concatenate(aug), np.tile(y_tr, len(aug))
flat = lambda a: a.reshape(len(a), -1)
for name, (Xt, yt) in {"original train": (X_tr, y_tr), "augmented train (6x)": (X_aug, y_aug)}.items():
    knn = KNeighborsClassifier(3).fit(flat(Xt), yt)
    print(f"{name:<21} accuracy on clean test={knn.score(flat(X_te), y_te):.3f} | on shifted test={knn.score(flat(X_te_shifted), y_te):.3f}")
```

## Practice

1. Build a colour-histogram classifier for simple images (sky vs grass).
2. Visualise the Sobel edges of a digit as ASCII art.
3. Add horizontal flips to the augmentation. Why is that a bad idea for digits?

---

[⬅ Day 077](../Day-077-Text-Classification-and-Sentiment-Analysis/README.md) · [🏠 Home](../README.md) · [Day 079 ➡](../Day-079-Reinforcement-Learning-Basics-Bandits-and-Q-Learning/README.md)
