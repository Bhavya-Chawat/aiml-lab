import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

iris = load_iris()
X_train, X_test, y_train, y_test = train_test_split(
    iris.data, iris.target, test_size=0.3, random_state=1)

def sigmoid(z):
    return 1 / (1 + np.exp(-z))

y_train = (y_train != 0) * 1
y_test  = (y_test  != 0) * 1

w = np.zeros(X_train.shape[1])
b = 0
for _ in range(5000):
    z = X_train @ w + b          # z = wᵀx + b
    h = sigmoid(z)               # predicted probability (0 to 1)
    error = h - y_train          # how wrong we are
    w -= 0.1 * (X_train.T @ error) / len(y_train)   # nudge weights
    b -= 0.1 * error.mean()                          # nudge bias
z = X_test @ w + b
y_pred = (sigmoid(z) > 0.5).astype(int)   # >0.5 → class 1

print("Predictions:", iris.target_names[y_pred])
print("Actual:     ", iris.target_names[y_test])
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("\nClassification Report:\n",
      classification_report(y_test, y_pred, target_names=['setosa', 'not-setosa']))
