import numpy as np
from sklearn.datasets import load_iris
X, y = load_iris(return_X_y=True)
y = (y != 0) * 1
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

w, b = np.zeros(4), 0
for i in range(1000):
    a = 1 / (1 + np.exp(-(X_train @ w + b)))
    w = w - 0.1 * X_train.T @ (a - y_train) / len(y_train)
    b = b - 0.1 * np.mean(a - y_train)
    if i % 200 == 0:
        print("Iteration", i, "Cost:", -np.mean(y_train * np.log(a) + (1 - y_train) * np.log(1 - a)))

y_pred = (1 / (1 + np.exp(-(X_test @ w + b))) > 0.5) * 1
print("Accuracy:", np.mean(y_pred == y_test) * 100, "%")
