# Day 013 · Linear Algebra for ML: Vectors, Dot Products and Norms — Vector operations and the meaning of a dot product
# Run: python example_1.py

import numpy as np

a = np.array([3.0, 4.0])
b = np.array([4.0, 3.0])
c = np.array([-4.0, 3.0])
print("a + b =", a + b, "| 2a =", 2 * a)
print("a · b =", a @ b, "| a · c =", a @ c, "(0 -> perpendicular)")
for name, v in [("b", b), ("c", c), ("-a", -a)]:
    cos = a @ v / (np.linalg.norm(a) * np.linalg.norm(v))
    print(f"angle between a and {name}: {np.degrees(np.arccos(np.clip(cos, -1, 1))):6.1f}°  cosine={cos:+.2f}")
