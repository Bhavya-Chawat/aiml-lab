import math
import pandas as pd
df = pd.read_csv("train.csv")
df = df[["Survived", "Pclass", "Sex", "Age", "Fare"]]
df["Age"] = df["Age"].fillna(df["Age"].median())
df["Sex"] = (df["Sex"] == "male") * 1
X = df[["Pclass", "Sex", "Age", "Fare"]].values
y = df["Survived"].values
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, classification_report

names = ["Died", "Survived"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=1)

prior, mean, var = {}, {}, {}
for c in [0, 1]:
    data = X_train[y_train == c]
    prior[c] = len(data) / len(X_train)
    mean[c] = data.mean(axis=0)
    var[c] = data.var(axis=0)

def gaussian(x, m, v):
    return math.exp(-(x - m) ** 2 / (2 * v)) / math.sqrt(2 * math.pi * v)

def predict(x_test):
    scores = {}
    for c in [0, 1]:
        score = math.log(prior[c])
        for i in range(len(x_test)):
            score += math.log(gaussian(x_test[i], mean[c][i], var[c][i]))
        scores[c] = score
    return max(scores, key=scores.get)

y_pred = []
correct = 0
for x, actual in zip(X_test, y_test):
    predicted = predict(x)
    y_pred.append(predicted)
    print("Predicted:", names[predicted], "| Actual:", names[actual])
    if predicted == actual:
        correct += 1
print("Accuracy:", correct / len(y_test) * 100, "%")

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=names))