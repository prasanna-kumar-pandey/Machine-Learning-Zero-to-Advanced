# Day 088 · Convolutional Neural Networks (CNNs) — A convolution from scratch: edge detection
# Run: python example_1.py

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
