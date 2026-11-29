import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
X, y = load_iris(return_X_y=True)
k = 3
np.random.seed(0)
c = X[np.random.choice(len(X), k, replace=False)]
for _ in range(100):
    labels = np.linalg.norm(X[:, None] - c, axis=2).argmin(axis=1)
    new_c = np.array([X[labels == i].mean(0) for i in range(k)])
    if np.allclose(new_c, c):
        break
    c = new_c
print("Final centroids:\n", c)

plt.scatter(X[:, 0], X[:, 1], c=labels)
plt.scatter(c[:, 0], c[:, 1], c='black', marker='x')
plt.show()
