import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
df = pd.read_csv("train.csv")
df["Age"] = df["Age"].fillna(df["Age"].median())
df["Sex"] = (df["Sex"] == "male") * 1
X = df[["Pclass", "Sex", "Age", "Fare"]].values
y = df["Survived"].values
X = (X - X.mean(0)) / X.std(0)
k = 2
np.random.seed(0)
c = X[np.random.choice(len(X), k, replace=False)]
for _ in range(100):
    labels = np.linalg.norm(X[:, None] - c, axis=2).argmin(axis=1)
    new_c = np.array([X[labels == i].mean(0) for i in range(k)])
    if np.allclose(new_c, c):
        break
    c = new_c
print("Final centroids:\n", c)

plt.scatter(X[:, 2], X[:, 3], c=labels)
plt.scatter(c[:, 2], c[:, 3], c='black', marker='x')
plt.show()
