import numpy as np
import pandas as pd
df = pd.read_csv("train.csv")
df["Age"] = df["Age"].fillna(df["Age"].median())
df["Sex"] = (df["Sex"] == "male") * 1
X = df[["Pclass", "Sex", "Age", "Fare"]].values
y = df["Survived"].values
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, classification_report
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=1)

scores = []
for c in np.unique(y):
    Xc = X_train[y_train == c]
    m, v = Xc.mean(0), Xc.var(0)
    log_gauss = -0.5 * np.log(2 * np.pi * v) - (X_test - m) ** 2 / (2 * v)
    scores.append(np.log(len(Xc) / len(X_train)) + log_gauss.sum(axis=1))
y_pred = np.argmax(scores, axis=0)

print("Accuracy:", np.mean(y_pred == y_test) * 100, "%")
print(confusion_matrix(y_test, y_pred))
print(classification_report(y_test, y_pred))
