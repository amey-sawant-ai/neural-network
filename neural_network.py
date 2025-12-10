import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as patches

data = pd.read_csv('./train.csv')
print(f"Loaded {data.shape[0]} images")



X_train = data.iloc[:10000, 1:].values / 255.0
y_train = data.iloc[:10000, 0].values

X_test = data.iloc[:, 1:].values / 255.0
y_test = data.iloc[:, 0].values

print(f"Training set: {X_train.shape[0]} images")
print(f"Test set: {X_test.shape[0]} images")

def relu(x):
    return np.maximum(0, x)

def softmax(x):
    exp_vals = np.exp(x - np.max(x, axis=1, keepdims=True))
    return exp_vals / np.sum(exp_vals, axis=1, keepdims=True)

w1 = np.random.randn(784, 256) * np.sqrt(2.0 / 784)
b1 = np.zeros((1, 256))
w2 = np.random.randn(256, 128) * np.sqrt(2.0 / 256)
b2 = np.zeros((1, 128))
w3 = np.random.randn(128, 64) * np.sqrt(2.0 / 128)
b3 = np.zeros((1, 64))
w4 = np.random.randn(64, 10) * np.sqrt(2.0 / 64)
b4 = np.zeros((1, 10))

learning_rate = 0.3
decay_rate = 0.98
batch_size = 64
lambda_reg = 0.0001

print("Training...")

training_accuracies = []
learning_rates = []

for epoch in range(150):
    current_lr = learning_rate * (decay_rate ** epoch)
    total_accuracy = 0
    num_batches = 0
    
    indices = np.random.permutation(X_train.shape[0])
    X_train_shuffled = X_train[indices]
    y_train_shuffled = y_train[indices]
    
    for i in range(0, X_train.shape[0], batch_size):
        X_batch = X_train_shuffled[i:i+batch_size]
        y_batch = y_train_shuffled[i:i+batch_size]
        
        z1 = np.dot(X_batch, w1) + b1
        a1 = relu(z1)
        a1 *= (np.random.rand(*a1.shape) > 0.2) / 0.8
        
        z2 = np.dot(a1, w2) + b2
        a2 = relu(z2)
        a2 *= (np.random.rand(*a2.shape) > 0.2) / 0.8
        
        z3 = np.dot(a2, w3) + b3
        a3 = relu(z3)
        a3 *= (np.random.rand(*a3.shape) > 0.2) / 0.8
        
        z4 = np.dot(a3, w4) + b4
        a4 = softmax(z4)
        
        predictions = np.argmax(a4, axis=1)
        batch_accuracy = np.mean(predictions == y_batch)
        total_accuracy += batch_accuracy
        num_batches += 1
        
        m = X_batch.shape[0]
        dz4 = a4.copy()
        dz4[range(m), y_batch] -= 1
        dz4 /= m
        
        dw4 = np.dot(a3.T, dz4) + lambda_reg * w4
        db4 = np.sum(dz4, axis=0, keepdims=True)
        
        da3 = np.dot(dz4, w4.T)
        dz3 = da3.copy()
        dz3[z3 <= 0] = 0
        
        dw3 = np.dot(a2.T, dz3) + lambda_reg * w3
        db3 = np.sum(dz3, axis=0, keepdims=True)
        
        da2 = np.dot(dz3, w3.T)
        dz2 = da2.copy()
        dz2[z2 <= 0] = 0
        
        dw2 = np.dot(a1.T, dz2) + lambda_reg * w2
        db2 = np.sum(dz2, axis=0, keepdims=True)
        
        da1 = np.dot(dz2, w2.T)
        dz1 = da1.copy()
        dz1[z1 <= 0] = 0
        
        dw1 = np.dot(X_batch.T, dz1) + lambda_reg * w1
        db1 = np.sum(dz1, axis=0, keepdims=True)
        
        w4 -= current_lr * dw4
        b4 -= current_lr * db4
        w3 -= current_lr * dw3
        b3 -= current_lr * db3
        w2 -= current_lr * dw2
        b2 -= current_lr * db2
        w1 -= current_lr * dw1
        b1 -= current_lr * db1
    
    avg_accuracy = total_accuracy / num_batches
    training_accuracies.append(avg_accuracy)
    learning_rates.append(current_lr)
    
    if epoch % 30 == 0:
        print(f"Epoch {epoch}: Accuracy {avg_accuracy:.1%}, LR: {current_lr:.4f}")

z1 = np.dot(X_test, w1) + b1
a1 = relu(z1)
z2 = np.dot(a1, w2) + b2
a2 = relu(z2)
z3 = np.dot(a2, w3) + b3
a3 = relu(z3)
z4 = np.dot(a3, w4) + b4
a4 = softmax(z4)
predictions = np.argmax(a4, axis=1)
test_accuracy = np.mean(predictions == y_test)

print(f"Test accuracy: {test_accuracy:.1%}")

for i in range(3):
    print(f"Actual: {y_test[i]}, Predicted: {predictions[i]}")
