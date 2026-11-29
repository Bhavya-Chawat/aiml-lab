import numpy as np
from collections import Counter
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

iris = load_iris()
X_train, X_test, y_train, y_test = train_test_split(
    iris.data, iris.target, test_size=0.3, random_state=1)

def predict(x, k=3):
    dist = np.linalg.norm(X_train - x, axis=1)
    idx = dist.argsort()[:k]
    return Counter(y_train[idx]).most_common(1)[0][0]

y_pred = np.array([predict(x) for x in X_test])

print("Accuracy:", accuracy_score(y_test, y_pred))
print("Predictions:", iris.target_names[y_pred])
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("\nClassification Report:\n",
      classification_report(y_test, y_pred, target_names=iris.target_names))
