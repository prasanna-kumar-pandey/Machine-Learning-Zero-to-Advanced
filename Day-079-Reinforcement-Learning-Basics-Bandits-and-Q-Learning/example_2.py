# Day 079 · Reinforcement Learning Basics: Bandits and Q-Learning — Q-learning on a grid world
# Run: python example_2.py

import numpy as np

grid = ["S...#",
        ".#..#",
        "...#.",
        "#...G"]
H, W = len(grid), len(grid[0])
moves = [(-1, 0), (1, 0), (0, -1), (0, 1)]; arrows = "↑↓←→"
rng = np.random.default_rng(0)
Q = np.zeros((H, W, 4))

def step(r, c, a):
    nr, nc = r + moves[a][0], c + moves[a][1]
    if not (0 <= nr < H and 0 <= nc < W) or grid[nr][nc] == "#":
        return r, c, -5, False                 # hitting a wall hurts
    if grid[nr][nc] == "G":
        return nr, nc, 100, True
    return nr, nc, -1, False                   # every step costs a little, so shorter paths win

alpha, gamma, eps = 0.5, 0.95, 0.2
for episode in range(800):
    r, c = 0, 0
    for _ in range(100):
        a = rng.integers(4) if rng.random() < eps else int(np.argmax(Q[r, c]))
        nr, nc, reward, done = step(r, c, a)
        Q[r, c, a] += alpha * (reward + gamma * np.max(Q[nr, nc]) * (not done) - Q[r, c, a])
        r, c = nr, nc
        if done:
            break
for i in range(H):
    print(" ".join(grid[i][j] if grid[i][j] in "#G" else arrows[int(np.argmax(Q[i, j]))] for j in range(W)))
r, c, path = 0, 0, [(0, 0)]
while grid[r][c] != "G" and len(path) < 20:
    r, c, *_ = step(r, c, int(np.argmax(Q[r, c]))); path.append((r, c))
print("learned path from S to G:", path, f"({len(path) - 1} steps)")
