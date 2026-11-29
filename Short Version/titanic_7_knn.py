import numpy as np
import pandas as pd
df = pd.read_csv("train.csv")
df["Age"] = df["Age"].fillna(df["Age"].median())
df["Sex"] = (df["Sex"] == "male") * 1
X = df[["Pclass", "Sex", "Age", "Fare"]].values
y = df["Survived"].values
X = (X - X.mean(0)) / X.std(0)
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, classification_report
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=1)

k = int(input("Enter K: "))
y_pred = []
for x in X_test:
    nearest = np.linalg.norm(X_train - x, axis=1).argsort()[:k]
    y_pred.append(np.bincount(y_train[nearest]).argmax())

print("Accuracy:", np.mean(y_pred == y_test) * 100, "%")
print(confusion_matrix(y_test, y_pred))
print(classification_report(y_test, y_pred))
