import math
import random
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris

X = load_iris().data
k = 3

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

print("Final centroids:")
print(centroids)

colors = ['r', 'g', 'b']
for i in range(k):
    plt.scatter(X[labels == i, 0], X[labels == i, 1], c=colors[i], label=f'Cluster {i+1}')
plt.scatter(centroids[:, 0], centroids[:, 1], marker='x', c='black', label='Centroids')
plt.title('K-Means Clustering on Iris Dataset')
plt.xlabel('Sepal Length')
plt.ylabel('Sepal Width')
plt.legend()
plt.show()