import numpy as np

np.random.seed(4)

print('Creating XOR dataset...')
x_s = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
y_s = np.array([[0], [1], [1], [0]])
print()

print('Initializing weights (w1, w2) and biases (b1, b2)...')
input_size = 2
hidden_size = 4
output_size = 1
# Increased weight scale from 0.01 to 0.5 for better gradient flow
w1 = np.random.randn(input_size, hidden_size) * 0.5  
b1 = np.zeros((1, hidden_size))
w2 = np.random.randn(hidden_size, output_size) * 0.5
b2 = np.zeros((1, output_size))
print(f'\tw1:\n\t{w1}')
print(f'\tb1:\n\t{b1}')
print(f'\tw2:\n\t{w2}')
print(f'\tb2:\n\t{b2}')
print()


def relu(x):
    return np.maximum(0, x)

def relu_derivative(x):
    return np.where(x > 0, 1, 0)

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
lr = 0.25
epochs = 500
for e in range(epochs):
    total_loss = 0
    for i in range(len(x_s)):

        x = x_s[i].reshape(1, 2)
        y = y_s[i].reshape(1, 1)

        # Forward pass
        z1 = np.dot(x, w1) + b1
        a1 = tanh(z1)
        z2 = np.dot(a1, w2) + b2
        a2 = sigmoid(z2)

        err = y - a2
        total_loss += 0.5 * np.square(err).sum()

        # Backpropagation
        grad_b2 = -err * sigmoid_derivative(z2)  # shape (1 x 1)
        grad_w2 = np.dot(a1.T, -err * sigmoid_derivative(z2))  # (4 x 1) = (4 x 1) dot (1 x 1)
        grad_b1 = np.dot(-err * sigmoid_derivative(z2), w2.T) * tanh_derivative(z1)  # (1 x 4)
        grad_w1 = np.dot(x.T, np.dot(-err * sigmoid_derivative(z2), w2.T) * tanh_derivative(z1))  # (2 x 4) = (2 x 1) dot (1 x 4)

        # Update weights and biases
        w1 -= lr * grad_w1
        b1 -= lr * grad_b1
        w2 -= lr * grad_w2
        b2 -= lr * grad_b2

    if (e + 1) % 50 == 0:
        avg_loss = total_loss / len(x_s)
        print(f'Epoch {e + 1}: Average Loss: {avg_loss:.3f}')
print()


def predict(x_input):
    z1 = np.dot(x_input, w1) + b1
    a1 = tanh(z1)
    z2 = np.dot(a1, w2) + b2
    a2 = sigmoid(z2)
    return a2


print("Testing XOR dataset...")
for i in range(len(x_s)):
    x = x_s[i].reshape(1, -1)
    y = y_s[i][0]
    pred = predict(x)
    pred_class = 1 if pred >= 0.5 else 0
    print(f"Input: {x_s[i]} | Target: {y} | Predicted: {pred[0][0]:.4f} | Class: {pred_class}")
