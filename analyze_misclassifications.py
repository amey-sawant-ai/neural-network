import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Load data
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

# Load trained weights (we'll train quickly for this analysis)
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

print("Training model for misclassification analysis...")

for epoch in range(100):  # Faster training for analysis
    current_lr = learning_rate * (decay_rate ** epoch)
    
    indices = np.random.permutation(X_train.shape[0])
    X_train_shuffled = X_train[indices]
    y_train_shuffled = y_train[indices]
    
    for i in range(0, X_train.shape[0], batch_size):
        X_batch = X_train_shuffled[i:i+batch_size]
        y_batch = y_train_shuffled[i:i+batch_size]
        
        # Forward pass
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
        
        # Backward pass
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
        
        # Update weights
        w4 -= current_lr * dw4
        b4 -= current_lr * db4
        w3 -= current_lr * dw3
        b3 -= current_lr * db3
        w2 -= current_lr * dw2
        b2 -= current_lr * db2
        w1 -= current_lr * dw1
        b1 -= current_lr * db1

print("Training complete! Analyzing misclassifications...")

# Test on a subset for faster analysis
test_subset = 5000
X_analysis = X_test[:test_subset]
y_analysis = y_test[:test_subset]

# Get predictions without dropout
z1 = np.dot(X_analysis, w1) + b1
a1 = relu(z1)
z2 = np.dot(a1, w2) + b2
a2 = relu(z2)
z3 = np.dot(a2, w3) + b3
a3 = relu(z3)
z4 = np.dot(a3, w4) + b4
a4 = softmax(z4)
predictions = np.argmax(a4, axis=1)
probabilities = np.max(a4, axis=1)

# Find misclassified images
misclassified_mask = predictions != y_analysis
misclassified_indices = np.where(misclassified_mask)[0]
misclassified_images = X_analysis[misclassified_mask]
misclassified_actual = y_analysis[misclassified_mask]
misclassified_predicted = predictions[misclassified_mask]
misclassified_confidence = probabilities[misclassified_mask]

accuracy = np.mean(predictions == y_analysis)
print(f"Accuracy on {test_subset} images: {accuracy:.1%}")
print(f"Found {len(misclassified_indices)} misclassified images")

# Create comprehensive misclassification analysis
plt.style.use('dark_background')
fig = plt.figure(figsize=(20, 16))
fig.patch.set_facecolor('#1a1a1a')

# Show misclassified images
print("Creating misclassification analysis visualization...")

# Top section: Worst misclassifications (lowest confidence)
worst_indices = np.argsort(misclassified_confidence)[-20:]  # Highest confidence wrong predictions
gs = fig.add_gridspec(4, 10, hspace=0.4, wspace=0.3)

for i in range(min(20, len(worst_indices))):
    idx = worst_indices[i]
    row = i // 10
    col = i % 10
    
    ax = fig.add_subplot(gs[row, col])
    img = misclassified_images[idx].reshape(28, 28)
    
    ax.imshow(img, cmap='gray')
    actual = misclassified_actual[idx]
    predicted = misclassified_predicted[idx]
    confidence = misclassified_confidence[idx]
    
    ax.set_title(f'A:{actual} P:{predicted}\\nConf:{confidence:.2f}', 
                fontsize=10, color='red', fontweight='bold')
    ax.axis('off')

# Add title for worst predictions
fig.text(0.5, 0.95, '🔍 MISCLASSIFICATION ANALYSIS - Highest Confidence Wrong Predictions', 
         ha='center', fontsize=20, fontweight='bold', color='white')

# Confusion matrix style analysis
confusion_counts = np.zeros((10, 10))
for actual, predicted in zip(misclassified_actual, misclassified_predicted):
    confusion_counts[actual, predicted] += 1

# Bottom section: Analysis stats
ax_stats = fig.add_subplot(gs[2:4, :])
ax_stats.axis('off')

# Calculate which digits are most commonly confused
most_confused_pairs = []
for i in range(10):
    for j in range(10):
        if i != j and confusion_counts[i, j] > 0:
            most_confused_pairs.append((i, j, int(confusion_counts[i, j])))

most_confused_pairs.sort(key=lambda x: x[2], reverse=True)

stats_text = f'''
📊 MISCLASSIFICATION STATISTICS

🎯 Overall Accuracy: {accuracy:.1%} ({len(predictions) - len(misclassified_indices):,} correct out of {len(predictions):,})
❌ Total Misclassified: {len(misclassified_indices)} images
📈 Error Rate: {len(misclassified_indices)/len(predictions):.2%}

🔥 MOST COMMON CONFUSIONS:
'''

for i, (actual, predicted, count) in enumerate(most_confused_pairs[:10]):
    stats_text += f"   {i+1}. Digit {actual} → Digit {predicted}: {count} times\\n"

stats_text += f'''

💡 INSIGHTS:
   • Model confidence on wrong predictions: {np.mean(misclassified_confidence):.2f} average
   • Some digits are inherently harder to distinguish
   • Handwriting variations cause most errors
   • Edge cases: unclear/ambiguous handwriting

🧠 MODEL PERFORMANCE:
   • Strong overall performance with {accuracy:.1%} accuracy
   • Misclassifications often involve similar-looking digits
   • High confidence wrong predictions indicate challenging cases
'''

ax_stats.text(0.05, 0.95, stats_text, fontsize=12, color='white', 
              fontweight='bold', va='top', transform=ax_stats.transAxes)

plt.tight_layout()
plt.savefig('misclassification_analysis.png', dpi=300, bbox_inches='tight', 
           facecolor='#1a1a1a', edgecolor='none')
plt.show()

print("\\n🔍 Misclassification analysis complete!")
print(f"📸 Saved visualization as 'misclassification_analysis.png'")
print(f"🎯 Your model achieves {accuracy:.1%} accuracy")
print(f"📊 Most confused pair: {most_confused_pairs[0][0]} → {most_confused_pairs[0][1]} ({most_confused_pairs[0][2]} times)")