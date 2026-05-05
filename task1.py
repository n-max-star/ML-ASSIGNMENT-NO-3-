import numpy as np
import matplotlib.pyplot as plt

# Dataset
np.random.seed(42)
hours = np.random.uniform(1, 10, 200)
sleep = np.random.uniform(3, 9, 200)
labels = ((hours*0.7 + sleep*0.3) > 5.5).astype(int)

X = np.column_stack((hours, sleep))
y = labels.reshape(-1, 1)

# Sigmoid
def sigmoid(z):
    return 1 / (1 + np.exp(-z))

# Training
w = np.zeros((2,1))
b = 0
losses = []
lr = 0.1
epochs = 1000

for i in range(epochs):
    z = X @ w + b
    y_hat = sigmoid(z)
    loss = -(1/len(y)) * np.sum(y*np.log(y_hat+1e-9) + (1-y)*np.log(1-y_hat+1e-9))
    losses.append(loss)
    dw = (X.T @ (y_hat - y)) / len(y)
    db = np.mean(y_hat - y)
    w -= lr * dw
    b -= lr * db

# Plot loss
plt.plot(losses)
plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.title("Training Loss")
plt.show()

# Accuracy
preds = (sigmoid(X @ w + b) >= 0.5).astype(int)
acc = np.mean(preds == y) * 100
print(f"Accuracy: {acc:.2f}%")
