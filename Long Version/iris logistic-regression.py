import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split

def sigmoid(z):
    return 1 / (1 + np.exp(-z))

iris = load_iris()
X = iris.data
y = (iris.target != 0) * 1

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

np.random.seed(0)
w = np.random.randn(X.shape[1]) * 0.01
b = np.random.randn() * 0.01
alpha = 0.1
num_iterations = 1000
m = len(y_train)

for i in range(num_iterations):
    z = np.dot(X_train, w) + b
    a = sigmoid(z)
    cost = -np.mean(y_train * np.log(a) + (1 - y_train) * np.log(1 - a))
    dw = np.dot(X_train.T, a - y_train) / m
    db = np.sum(a - y_train) / m
    w = w - alpha * dw
    b = b - alpha * db
    if i % 200 == 0:
        print("Iteration", i, "Cost:", cost)

y_pred = (sigmoid(np.dot(X_test, w) + b) > 0.5) * 1
print("Predicted:", y_pred)
print("Actual:   ", y_test)
print("Accuracy:", np.mean(y_pred == y_test) * 100, "%") 