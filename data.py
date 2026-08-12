import numpy as np
import pandas as pd
df = pd.read_csv('train.csv')
Y = df['Survived'].values
df = df.drop(columns=['PassengerId', 'Name', 'Ticket', 'Cabin', 'Survived'])
df['Age'] = df['Age'].fillna(df['Age'].mean())
df['Embarked'] = df['Embarked'].fillna(df['Embarked'].mode()[0])
df['Sex'] = df['Sex'].map({
    'male': 0,
    'female': 1
})
df = pd.get_dummies(df, columns=['Embarked'], drop_first=True)
df = df.astype(float)
X = df.values
def train_test_split(X, Y, test_ratio=0.2, seed=42):
    np.random.seed(seed)
    m = X.shape[0]
    indices = np.random.permutation(m)
    test_size = int(m * test_ratio)
    test_idx = indices[:test_size]
    train_idx = indices[test_size:]
    return X[train_idx], X[test_idx], Y[train_idx], Y[test_idx]
X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_ratio=0.2)
mean = X_train.mean(axis=0)
std = X_train.std(axis=0)
std[std == 0] = 1
X_train = (X_train - mean) / std
X_test = (X_test - mean) / std
def sigmoid(z):
    return 1 / (1 + np.exp(-z))
def compute_cost(x, y, w, b):
    m = len(x)
    cost = 0
    for i in range(m):
        f_x = sigmoid(np.dot(x[i], w) + b)
        f_x = np.clip(f_x, 1e-15, 1 - 1e-15)
        cost += (y[i] * np.log(f_x)) + ((1 - y[i]) * np.log(1 - f_x))
    cost = -cost / m
    return cost
def compute_gradient(x, y, w, b):
    m, n = x.shape
    dj_dw = np.zeros(n)
    dj_db = 0
    for i in range(m):
        f_x = sigmoid(np.dot(x[i], w) + b)
        err = f_x - y[i]
        dj_db += err
        for j in range(n):
            dj_dw[j] += err * x[i, j]
    dj_dw = dj_dw / m
    dj_db = dj_db / m
    return dj_dw, dj_db
def gradient_descent(x, y, w_in, b_in, alpha, iterations):
    J_history = []
    w = w_in.copy()
    b = b_in
    for i in range(iterations):
        dj_dw, dj_db = compute_gradient(x,y,w,b)
        w = w - alpha * dj_dw
        b = b - alpha * dj_db
        cost = compute_cost(x,y,w,b)
        J_history.append(cost)
        if i % 100 == 0 or i == iterations - 1:
            print(f"Iteration {i:4d}: Cost = {cost}")
    return w, b, J_history
def prediction(x, w, b):
    probabilities = sigmoid(np.dot(x, w) + b)
    return (probabilities >= 0.5).astype(int)
n = X_train.shape[1]
w_init = np.zeros(n)
b_init = 0.0
alpha = 0.1
num_iters = 3000
w_final, b_final, J_history = gradient_descent(X_train,Y_train,w_init,b_init,alpha,num_iters)
train_predictions = prediction(X_train,w_final,b_final)
test_predictions = prediction(X_test,w_final,b_final)
train_acc = np.mean(train_predictions == Y_train)
test_acc = np.mean(test_predictions == Y_test)
print(f"Train Accuracy: {train_acc * 100:.2f}%")
print(f"Test Accuracy: {test_acc * 100:.2f}%")
TP = np.sum((test_predictions == 1) & (Y_test == 1))
TN = np.sum((test_predictions == 0) & (Y_test == 0))
FP = np.sum((test_predictions == 1) & (Y_test == 0))
FN = np.sum((test_predictions == 0) & (Y_test == 1))
accuracy = (TP + TN) / (TP + TN + FP + FN)
precision = TP / (TP + FP) if (TP + FP) > 0 else 0
recall = TP / (TP + FN) if (TP + FN) > 0 else 0
f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
print("Confusion Matrix:")
print(f"TP: {TP}")
print(f"TN: {TN}")
print(f"FP: {FP}")
print(f"FN: {FN}")
print("#"*50)
print(f"Accuracy:  {accuracy * 100:.2f}%")
print(f"Precision: {precision * 100:.2f}%")
print(f"Recall:    {recall * 100:.2f}%")
print(f"F1 Score:  {f1 * 100:.2f}%")
