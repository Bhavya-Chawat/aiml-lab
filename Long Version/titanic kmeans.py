import math
import random
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
df = pd.read_csv("train.csv")
df = df[["Survived", "Pclass", "Sex", "Age", "Fare"]]
df["Age"] = df["Age"].fillna(df["Age"].median())
df["Sex"] = (df["Sex"] == "male") * 1
X = df[["Pclass", "Sex", "Age", "Fare"]].values
y = df["Survived"].values
X = (X - X.mean(axis=0)) / X.std(axis=0)
k = 2

random.seed(0)
centroids = X[random.sample(range(len(X)), k)]

for _ in range(100):
    labels = []
    for x in X:
        distances = [math.dist(x, c) for c in centroids]
        labels.append(distances.index(min(distances)))
    labels = np.array(labels)

    new_centroids = np.array([X[labels == i].mean(axis=0) for i in range(k)])
    if np.allclose(new_centroids, centroids):
        break
    centroids = new_centroids

print("Final centroids (Pclass, Sex, Age, Fare - scaled):")
print(centroids)

colors = ['r', 'g']
for i in range(k):
    plt.scatter(X[labels == i, 2], X[labels == i, 3], c=colors[i], label=f'Cluster {i+1}')
plt.scatter(centroids[:, 2], centroids[:, 3], marker='x', c='black', label='Centroids')
plt.title('K-Means Clustering on Titanic Dataset')
plt.xlabel('Age (scaled)')
plt.ylabel('Fare (scaled)')
plt.legend()
plt.show()
