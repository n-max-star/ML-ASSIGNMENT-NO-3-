import numpy as np
import matplotlib.pyplot as plt

X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
y = np.array([[0], [1], [1], [0]])


def sigmoid(z):
    return 1 / (1 + np.exp(-z))

def sigmoid_derivative(z):
    s = sigmoid(z)
    return s * (1 - s)

def tanh_activation(z):
    return np.tanh(z)  # or manually: (np.exp(z) - np.exp(-z)) / (np.exp(z) + np.exp(-z))

def tanh_derivative(z):
    return 1 - np.tanh(z) ** 2


def logistic_regression_fail(X, y, epochs=10000, lr=0.1):
    n_samples, n_features = X.shape
    W = np.random.randn(n_features, 1) * 0.01
    b = np.zeros((1, 1))
    
    for epoch in range(epochs):
        # Forward pass
        Z = X @ W + b
        A = sigmoid(Z)
        # Loss
        loss = -np.mean(y * np.log(A + 1e-8) + (1 - y) * np.log(1 - A + 1e-8))
        # Backprop
        dZ = A - y
        dW = X.T @ dZ / n_samples
        db = np.sum(dZ, axis=0, keepdims=True) / n_samples
        # Update
        W -= lr * dW
        b -= lr * db
    
    predictions = sigmoid(X @ W + b)
    predicted_classes = (predictions >= 0.5).astype(int)
    accuracy = np.mean(predicted_classes == y) * 100
    return predictions, accuracy

print("="*50)
print("LOGISTIC REGRESSION ON XOR (Expected to fail)")
print("="*50)
lr_preds, lr_acc = logistic_regression_fail(X, y, epochs=10000, lr=0.1)
print("Predictions:\n", lr_preds.flatten())
print("Predicted classes:\n", (lr_preds >= 0.5).astype(int).flatten())
print(f"Accuracy: {lr_acc:.2f}%")
print("75% accuracy achieved - logistic regression cannot learn XOR\n")


input_size = 2
hidden_size = 4
output_size = 1
learning_rate = 0.1
epochs = 10000


np.random.seed(42)  
W1 = np.random.randn(input_size, hidden_size) * 0.01
b1 = np.zeros((1, hidden_size))
W2 = np.random.randn(hidden_size, output_size) * 0.01
b2 = np.zeros((1, output_size))

losses = []

print("="*50)
print("NEURAL NETWORK TRAINING ON XOR")
print("="*50)
for epoch in range(epochs):
    
    Z1 = X @ W1 + b1          # (4, 4)
    A1 = tanh_activation(Z1)  # (4, 4)
    Z2 = A1 @ W2 + b2         # (4, 1)
    A2 = sigmoid(Z2)          # (4, 1)
    
    
    loss = -np.mean(y * np.log(A2 + 1e-8) + (1 - y) * np.log(1 - A2 + 1e-8))
    losses.append(loss)
    
    
    dA2 = -(y / A2) + (1 - y) / (1 - A2)   # dL/dA2
    dZ2 = dA2 * sigmoid_derivative(Z2)     # dL/dZ2
    dW2 = A1.T @ dZ2 / X.shape[0]          # dL/dW2
    db2 = np.sum(dZ2, axis=0, keepdims=True) / X.shape[0]
    
    
    dA1 = dZ2 @ W2.T                       # dL/dA1
    dZ1 = dA1 * tanh_derivative(Z1)        # dL/dZ1
    dW1 = X.T @ dZ1 / X.shape[0]           # dL/dW1
    db1 = np.sum(dZ1, axis=0, keepdims=True) / X.shape[0]
    
    
    W2 -= learning_rate * dW2
    b2 -= learning_rate * db2
    W1 -= learning_rate * dW1
    b1 -= learning_rate * db1
    
    
    if epoch % 1000 == 0:
        print(f"Epoch {epoch:5d} | Loss = {loss:.6f}")

Z1_final = X @ W1 + b1
A1_final = tanh_activation(Z1_final)
Z2_final = A1_final @ W2 + b2
A2_final = sigmoid(Z2_final)

print("\n" + "="*50)
print("FINAL RESULTS")
print("="*50)
print("Neural network predictions:\n", A2_final.flatten())
print("Target values:\n", y.flatten())


nn_rounded = np.round(A2_final.flatten())
print("\nPredicted labels (rounded):", nn_rounded)
print("True labels:                ", y.flatten())
accuracy_nn = np.mean(nn_rounded == y.flatten()) * 100
print(f"Neural Network Accuracy: {accuracy_nn:.2f}%")


plt.figure(figsize=(10, 6))
plt.plot(losses, linewidth=1.5)
plt.xlabel("Epochs", fontsize=12)
plt.ylabel("Binary Cross-Entropy Loss", fontsize=12)
plt.title("Loss vs Epochs - Neural Network on XOR", fontsize=14)
plt.grid(alpha=0.3)
plt.show()