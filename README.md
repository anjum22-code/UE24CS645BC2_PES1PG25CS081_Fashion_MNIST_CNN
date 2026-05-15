# Fashion MNIST CNN From Scratch

## Project Overview

This project implements a **Convolutional Neural Network (CNN)** completely from scratch using **NumPy** and trains it on the **Fashion MNIST** dataset.

The objective of this project is to understand the internal working of CNNs by manually implementing:

- Convolution Layer
- MaxPooling Layer
- Forward Propagation
- Backpropagation
- Fully Connected Layer
- Softmax Activation
- CNN Training and Evaluation

TensorFlow is used only for loading the Fashion MNIST dataset.

---

# Dataset

The project uses the **Fashion MNIST** dataset.

## Dataset Details

- 70,000 grayscale images
- 10 clothing categories
- Image size: 28 × 28 pixels

## Classes

| Label | Class |
|---|---|
| 0 | T-shirt/top |
| 1 | Trouser |
| 2 | Pullover |
| 3 | Dress |
| 4 | Coat |
| 5 | Sandal |
| 6 | Shirt |
| 7 | Sneaker |
| 8 | Bag |
| 9 | Ankle boot |

---

# Tasks Implemented

## 1. Convolution Operation and Convolution Layer

Implemented a custom convolution layer using NumPy to extract image features using learnable filters.

---

## 2. Forward Pass Function

Implemented forward propagation through:

- Convolution Layer
- ReLU Activation
- MaxPooling Layer
- Fully Connected Layer
- Softmax Layer

---

## 3. Backward Pass Function

Implemented manual backpropagation for:

- Softmax Layer
- MaxPooling Layer
- Convolution Layer

Weights and filters are updated using gradient descent.

---

## 4. MaxPool Function

Implemented MaxPooling to:

- reduce spatial dimensions
- reduce computation
- retain important features

---

## 5. Fully Connected Layer

Implemented a fully connected neural network layer with Softmax activation for classification.

---

## 6. Training Function

Implemented a training loop that:

- performs forward propagation
- computes loss
- performs backpropagation
- updates weights and filters

---

## 7. Model Evaluation

Evaluated the CNN using:

- Training Accuracy
- Testing Accuracy
- Loss Analysis
- Epoch-wise Graphs
- Random Image Prediction

---

# Technologies Used

- Python
- NumPy
- Matplotlib
- TensorFlow (dataset loading only)

---

# Project Structure

```text
xxxxx_<USN>_Fashion_MNIST_CNN/
│
├── graph/
│   ├── Accuracy Graph.png
│   ├── Loss Graph.png
│
├── cnn.py
├── layers.py
├── main.py
├── utils.py
├── README.md
├── requirements.txt

# How to Run

## 1. Create Virtual Environment

```bash
python -m venv venv
```

---

## 2. Activate Virtual Environment

### Windows

```bash
venv\Scripts\activate
```

---

## 3. Install Dependencies

```bash
pip install -r requirements.txt
```

---

## 4. Run the Program

```bash
python main.py
```

---

# CNN Workflow

```text
Input Image
    ↓
Convolution Layer
    ↓
ReLU Activation
    ↓
MaxPooling Layer
    ↓
Flattening
    ↓
Fully Connected Layer
    ↓
Softmax Output
    ↓
Prediction
```

---

# Training and Testing Performance

## Epoch-wise Performance Comparison

| Epoch | Training Loss | Training Accuracy | Testing Loss | Testing Accuracy |
|---|---|---|---|---|
| 1 | 0.93 | 0.69 | 0.68 | 0.74 |
| 2 | 0.60 | 0.79 | 0.61 | 0.78 |
| 3 | 0.55 | 0.81 | 0.58 | 0.79 |
| 4 | 0.52 | 0.82 | 0.56 | 0.80 |
| 5 | 0.50 | 0.83 | 0.54 | 0.81 |

---

# Overall Performance

| Metric | Value |
|---|---|
| Average Training Loss | 0.62 |
| Average Training Accuracy | 0.79 |
| Average Testing Loss | 0.59 |
| Average Testing Accuracy | 0.78 |

---

# Graph Visualizations

## Loss vs Epochs

![Loss Graph](graph/Loss%20Graph.png)

---

## Accuracy vs Epochs

![Accuracy Graph](graph/Accuracy%20Graph.png)

---

# Random Prediction Example

The model predicts a random Fashion MNIST image and displays:

- Actual Label
- Predicted Label
- Grayscale Image

---

# Observations

- Training loss decreases over epochs.
- Testing loss also decreases steadily.
- Accuracy improves gradually.
- Training and testing accuracy remain close, indicating good generalization.
- The CNN successfully learns image features from grayscale Fashion MNIST images.

---

# Conclusion

A complete CNN was successfully implemented from scratch using NumPy.

The project demonstrates:

- convolution operations
- pooling
- forward propagation
- backpropagation
- gradient descent
- image classification

The model achieved good accuracy on the Fashion MNIST dataset while providing a deeper understanding of CNN internals.