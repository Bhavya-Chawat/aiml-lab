import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
df = pd.read_csv("train.csv")
df["Age"] = df["Age"].fillna(df["Age"].median())
df["Sex"] = (df["Sex"] == "male") * 1
X = df[["Pclass", "Sex", "Age", "Fare"]].values
y = df["Survived"].values

X = (X - X.mean(0)) / X.std(0)   # scaling

def kmeans(X, k):
    centroids = X[np.random.choice(X.shape[0], k, replace=False)]
    for _ in range(100):
        distances = np.linalg.norm(X[:, None] - centroids, axis=2)
        labels = np.argmin(distances, axis=1)
        centroids = np.array([X[labels == i].mean(0) for i in range(k)])
    return centroids, labels

k = 2
centroids, labels = kmeans(X, k)

colors = ['r', 'g']
for i in range(k):
    plt.scatter(X[labels == i, 2], X[labels == i, 3], c=colors[i], label=f'Cluster {i+1}')
plt.scatter(centroids[:, 2], centroids[:, 3], marker='x', c='black', label='Centroids')
plt.xlabel('Age (scaled)')
plt.ylabel('Fare (scaled)')
plt.legend()
plt.title('K-Means Clustering on Titanic Dataset')
plt.show()
