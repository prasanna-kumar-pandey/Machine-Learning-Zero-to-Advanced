# Day 067 · t-SNE, UMAP and Manifold Learning — Plotting embeddings (and UMAP if installed)
# Run: python example_3.py

import matplotlib.pyplot as plt
from sklearn.datasets import load_digits
from sklearn.manifold import TSNE

X, y = load_digits(return_X_y=True)
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
for ax, perp in zip(axes, [5, 50]):
    Z = TSNE(2, perplexity=perp, init="pca", random_state=0).fit_transform(X)
    sc = ax.scatter(Z[:, 0], Z[:, 1], c=y, cmap="tab10", s=5); ax.set_title(f"t-SNE perplexity={perp}")
fig.colorbar(sc, ax=axes, ticks=range(10))
try:
    import umap
    Zu = umap.UMAP(random_state=0).fit_transform(X)
    print("UMAP embedding shape:", Zu.shape)
except ImportError:
    print("pip install umap-learn  -> to try UMAP")
print("Different perplexities give different pictures: always try a few.")
plt.show()
