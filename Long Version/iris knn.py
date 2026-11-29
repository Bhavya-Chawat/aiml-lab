import math
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, classification_report

iris = load_iris()
X_train, X_test, y_train, y_test = train_test_split(
    iris.data, iris.target, test_size=0.3, random_state=1)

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
    print("Predicted:", iris.target_names[predicted], "| Actual:", iris.target_names[actual])
    if predicted == actual:
        correct += 1
print("Accuracy:", correct / len(y_test) * 100, "%")

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))
print("\nClassification Report:")
print(classification_report(y_test, y_pred))