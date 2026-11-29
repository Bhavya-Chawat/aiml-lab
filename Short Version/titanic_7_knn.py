import numpy as np
from collections import Counter
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import pandas as pd
df = pd.read_csv("train.csv")
df["Age"] = df["Age"].fillna(df["Age"].median())
df["Sex"] = (df["Sex"] == "male") * 1
X = df[["Pclass", "Sex", "Age", "Fare"]].values
y = df["Survived"].values

names = np.array(["Died", "Survived"])
X = (X - X.mean(0)) / X.std(0)   # scaling
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=1)

def predict(x, k=3):
    dist = np.linalg.norm(X_train - x, axis=1)
    idx = dist.argsort()[:k]
    return Counter(y_train[idx]).most_common(1)[0][0]

y_pred = np.array([predict(x) for x in X_test])

print("Accuracy:", accuracy_score(y_test, y_pred))
print("Predictions:", names[y_pred])
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("\nClassification Report:\n",
      classification_report(y_test, y_pred, target_names=names))
