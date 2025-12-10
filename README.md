# Neural Network from Scratch

🧠 **Deep Neural Network for MNIST Digit Recognition** - Built from scratch using NumPy

## 🎯 Results
- **97.1% accuracy** on 42,000 test images
- **4-layer deep architecture**: 784 → 256 → 128 → 64 → 10
- **Professional visualization** included for showcasing

## 🚀 Features
- **Mini-batch SGD** with learning rate decay
- **Dropout regularization** (20%)
- **L2 regularization**
- **He weight initialization**
- **Data shuffling** each epoch
- **Built from scratch** - no deep learning frameworks!

## 🛠️ Technologies
- **Python** - Core implementation
- **NumPy** - Matrix operations and mathematical functions  
- **Pandas** - Data loading and preprocessing
- **Matplotlib** - Visualization and results plotting

## 📊 Architecture
```
Input Layer:    784 neurons (28x28 pixel images)
Hidden Layer 1: 256 neurons (ReLU activation)
Hidden Layer 2: 128 neurons (ReLU activation) 
Hidden Layer 3: 64 neurons (ReLU activation)
Output Layer:   10 neurons (Softmax activation)
```

## 🎨 Visualization
The project includes a comprehensive 4-panel visualization showing:
- Neural network architecture diagram
- Training progress over epochs
- Sample predictions with accuracy
- Complete model statistics

## 📈 Training Process
- **Training data**: 10,000 MNIST images
- **Test data**: 42,000 MNIST images
- **Epochs**: 150 with learning rate decay
- **Batch size**: 64
- **Optimization**: Advanced SGD with momentum

## 🏃‍♂️ How to Run
```bash
python neural_network.py
```

## 📸 Results Preview
The model generates a professional visualization saved as `neural_network_results.png` - perfect for LinkedIn posts and portfolio showcasing!

---
💪 **Built to understand deep learning from the ground up!**
