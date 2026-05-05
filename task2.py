import numpy as np
import matplotlib.pyplot as plt

# Dataset (same as Q1)
np.random.seed(42)
hours = np.random.uniform(1, 10, 200)
sleep = np.random.uniform(3, 9, 200)
labels = ((hours*0.7 + sleep*0.3) > 5.5).astype(int)

X = np.column_stack((hours, sleep))
y = labels.reshape(-1, 1)

# Sigmoid
def sigmoid(z):
    return 1 / (1 + np.exp(-z))

# Training with L2 regularization
def train_reg(X, y, lam=0, lr=0.1, epochs=1000):
    m, n = X.shape
    w = np.zeros((n,1))
    b = 0
    losses = []
    for i in range(epochs):
        z = X @ w + b
        y_hat = sigmoid(z)
        # Loss with L2 penalty
        loss = -(1/m) * np.sum(y*np.log(y_hat+1e-9) + (1-y)*np.log(1-y_hat+1e-9)) \
               + (lam/(2*m)) * np.sum(w**2)
        losses.append(loss)
        # Gradients with regularization
        dw = (X.T @ (y_hat - y)) / m + (lam/m)*w
        db = np.mean(y_hat - y)   # bias not regularized
        w -= lr * dw
        b -= lr * db
    return w, b, losses

# Run λ = 0.1
w_reg_01, b_reg_01, losses_01 = train_reg(X, y, lam=0.1)
plt.figure(1)
plt.plot(losses_01, color='orange')
plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.title("Loss vs Epochs (λ = 0.1)")
plt.savefig('figure1.png')
plt.show()

# Run λ = 10
w_reg_10, b_reg_10, losses_10 = train_reg(X, y, lam=10)
plt.figure(2)
plt.plot(losses_10, color='green')
plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.title("Loss vs Epochs (λ = 10)")
plt.savefig('figure2.png')
plt.show()

# Print final weights
print(f"Lambda=0.1: w1={w_reg_01[0][0]:.4f}, w2={w_reg_01[1][0]:.4f}");
print(f"Lambda=10: w1={w_reg_10[0][0]:.4f}, w2={w_reg_10[1][0]:.4f}");