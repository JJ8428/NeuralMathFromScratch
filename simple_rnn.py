import random as r
import numpy as np

r.seed(4)
np.random.seed(4)

print('Creating Parity dataset...')
x_s_s = []
y_s = []
for a in range(100):
    x_s_s.append([r.randint(0, 1) for _ in range(5)])
    # y_s.append(1 if sum(x_s_s[-1]) / len(x_s_s[-1]) > 0.5 else 0)
    y_s.append(1 if sum(x_s_s[-1]) % 2 == 0 else 0)
x_s_s = np.array(x_s_s).reshape(-1, 5, 1)  # Shape: (100, 5, 1)
y_s = np.array(y_s).reshape(-1, 1)         # Shape: (100, 1)
print()

print('Initializing weights (w1, w2), hidden states (h) and biases (b1, b2)...')
input_size = 1
hidden_size = 10
output_size = 1
w1 = np.random.randn(input_size, hidden_size) * 0.5
wh = np.random.randn(hidden_size, hidden_size) * 0.5
w2 = np.random.randn(hidden_size, output_size) * 0.5
b1 = np.zeros((1, hidden_size))
b2 = np.zeros((1, output_size))
print()


def tanh(x):
    return np.tanh(x)

def tanh_derivative(x):
    return 1 - np.tanh(x)**2

def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def sigmoid_derivative(x):
    s = sigmoid(x)
    return s * (1 - s)


print('Training...')
lr = 0.01
epochs = 500
for e in range(epochs):
    total_loss = 0
    for i in range(len(x_s_s)):
        
        x_s = x_s_s[i]
        y = y_s[i]

        # Forward pass
        a1 = np.zeros((1, hidden_size))
        z1_history = []
        a1_history = [a1]
        for t in range(5):
            z1 = np.dot(x_s[t], w1) + np.dot(a1, wh) + b1
            a1 = tanh(z1)
            z1_history.append(z1)
            a1_history.append(a1)
        z2 = np.dot(a1, w2) + b2
        a2 = sigmoid(z2)

        # Loss
        err = y - a2
        total_loss += 0.5 * np.square(err).sum()

        # Backpropagation
        grad_b2 = -err * sigmoid_derivative(z2)
        grad_w2 = np.dot(a1.T, -err * sigmoid_derivative(z2))
        grad_wh = np.zeros_like(wh)
        grad_b1 = np.zeros_like(b1)
        grad_w1 = np.zeros_like(w1)
        dh = np.dot(-err * sigmoid_derivative(z2), w2.T) # d Loss / d a1 [5] (Last activation)
        for t in reversed(range(5)):
            grad_z1_t = dh * tanh_derivative(z1_history[t]) # d Loss / d a1 [5] * d a1[t] / d z1[t]
            grad_wh += np.dot(a1_history[t].T, grad_z1_t) # d Loss / d a1 [5] * d a1[t] / d z1[t] * d z1[t] / d wh
            grad_b1 += grad_z1_t # d Loss / d a1[t] * d a1[t] / d z1[t] * (d z1[t] / d b1 == 1)
            grad_w1 += np.dot(x_s[t].T, grad_z1_t) # d Loss / d a1 [5] * d a1[t] / d z1[t] * (d z1[t] / d w1 == x_s[t])
            '''
            Motivation for the last step:

            To calculate d Loss / d wh for iteration t - 1:
            d Loss / d a1[t-1] * d a1[t-1] / d z1[t-1] * d z1[t-1] / d wh =>

            --------------------dh----------------------
            d Loss / d a2 * d a2 / d z2 * d z2 / d a1[t] * d a1[t] / d z1[t] * d z1[t] / d a1[t-1] =>
            --------------------------------------------

            -----------------------grad_z1_t------------------------
            ---------------dh-----------------
            -err * sigmoid_derivative(z2) * w2 * tanh_derivative(z1) * wh
            ----------------------------------
            --------------------------------------------------------
            '''
            dh = np.dot(grad_z1_t, wh.T)
        
        # Update weights and biases
        w1 -= lr * grad_w1
        b1 -= lr * grad_b1
        wh -= lr * grad_wh
        w2 -= lr * grad_w2
        b2 -= lr * grad_b2

    if (e + 1) % 50 == 0:
        avg_loss = total_loss / len(x_s)
        print(f'Epoch {e + 1}: Average Loss: {avg_loss:.3f}')
print()


def predict(x_s_input):
    a1 = np.zeros((1, hidden_size))
    for x in x_s_input:
        z1 = np.dot(x, w1) + np.dot(a1, wh) + b1
        a1 = tanh(z1)
    z2 = np.dot(a1, w2) + b2
    a2 = sigmoid(z2)
    return a2


print("Testing Parity dataset...")
for _ in range(5):
    x_s = np.array([r.randint(0, 1) for _ in range(5)]).reshape(5, 1)
    total = np.sum(x_s)
    y_s = 1 if total % 2 == 0 else 0
    pred = predict(x_s)
    pred_class = 1 if pred[0][0] >= 0.5 else 0
    print(f"Input: {x_s.flatten()} | Target: {y_s} | Predicted: {pred[0][0]:.4f} | Class: {pred_class} | Correct: {y_s == pred_class}")