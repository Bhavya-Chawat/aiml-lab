import math
import pandas as pd
df = pd.read_csv("train.csv")
df = df[["Survived", "Pclass", "Sex", "Age", "Fare"]]
df["Age"] = df["Age"].fillna(df["Age"].median())
df["Sex"] = (df["Sex"] == "male") * 1
X = df[["Pclass", "Sex", "Age", "Fare"]].values
y = df["Survived"].values
X = (X - X.mean(axis=0)) / X.std(axis=0)
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, classification_report

names = ["Died", "Survived"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=1)

def knn(x_test, k):
    distances = []
    for x, y in zip(X_train, y_train):
        distances.append((math.dist(x_test, x), y))
    distances.sort()
    labels = [y for _, y in distances[:k]]
    return max(set(labels), key=labels.count)

k = int(input("Enter K: "))
y_pred = []
correct = 0
for x, actual in zip(X_test, y_test):
    predicted = knn(x, k)
    y_pred.append(predicted)
    print("Predicted:", names[predicted], "| Actual:", names[actual])
    if predicted == actual:
        correct += 1
print("Accuracy:", correct / len(y_test) * 100, "%")

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=names))
