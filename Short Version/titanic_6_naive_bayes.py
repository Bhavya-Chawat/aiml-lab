import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import pandas as pd
df = pd.read_csv("train.csv")
df["Age"] = df["Age"].fillna(df["Age"].median())
df["Sex"] = (df["Sex"] == "male") * 1
X = df[["Pclass", "Sex", "Age", "Fare"]].values
y = df["Survived"].values

names = np.array(["Died", "Survived"])
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=1)

classes = np.unique(y_train)
mean  = {c: X_train[y_train == c].mean(0) for c in classes}
var   = {c: X_train[y_train == c].var(0)  for c in classes}
prior = {c: np.mean(y_train == c)         for c in classes}

def gaussian(x, m, v):
    return np.exp(-(x - m)**2 / (2 * v)) / np.sqrt(2 * np.pi * v)

def predict(x):
    post = [prior[c] * np.prod(gaussian(x, mean[c], var[c])) for c in classes]
    return classes[np.argmax(post)]
y_pred = np.array([predict(x) for x in X_test])

print("Accuracy:", accuracy_score(y_test, y_pred))
print("Predictions:", names[y_pred])
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("\nClassification Report:\n",
      classification_report(y_test, y_pred, target_names=names))
