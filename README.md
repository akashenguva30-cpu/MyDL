# MyDL

### A Neural Network Library Built From Scratch Using NumPy

MyDL is an educational deep learning library developed using Python and NumPy. It is an exploration of the mathematical foundations and internal mechanisms of neural networks through hands-on implementation.

Instead of relying entirely on high-level deep learning frameworks, MyDL implements fundamental components such as neural network layers, activation functions, loss functions, optimization algorithms, normalization techniques, and training utilities from scratch.

The primary objective is to understand how neural networks learn, how gradients propagate through a network, and how optimization algorithms update model parameters.

---

## Objectives

- Understand the mathematical foundations of neural networks.
- Implement forward propagation and backpropagation from scratch.
- Explore different optimization algorithms and their behaviour.
- Implement normalization and regularization techniques.
- Understand gradient computation and validate it using numerical gradient checking.
- Build modular and reusable neural network components.
- Experiment with training dynamics and convergence.

---

## Features

### 1. Neural Network Layers and Activations

**Layers**
- Dense (Fully Connected)
- Batch Normalization
- Layer Normalization
- Group Normalization
- RMS Normalization
- Dropout

**Activation Functions**
- ReLU
- Sigmoid

### 2. Loss Functions

- Mean Squared Error (MSE)
- Binary Cross-Entropy (BCE)

### 3. Optimization Algorithms

- Stochastic Gradient Descent (SGD)
- Momentum
- Nesterov Momentum
- AdaGrad
- RMSprop
- Adam
- AdamW

### 4. Learning Rate Scheduling

- Step Decay
- Exponential Decay
- Cosine Decay
- Linear Warmup

### 5. Regularization

- L1 Regularization
- L2 Regularization
- Dropout

### 6. Training Infrastructure

- Sequential model implementation
- Forward and backward propagation
- Training functionality
- Checkpoint management
- Early stopping

### 7. Gradient Checking

Numerical gradient checking using finite-difference approximations to validate analytical gradients calculated through backpropagation.

### 8. Testing and Experiments

- Unit tests using pytest
- Layer and optimizer experiments
- Neural network training experiments
- XOR classification experiment

---

## Project Structure

```text
mydl/
│
├── experiments/       # Neural network experiments
│
├── layers/            # Layers, activations and normalization
│
├── losses/            # Loss function implementations
│
├── notes/             # Learning notes and documentation
│
├── optimizers/        # Optimization algorithms and LR schedules
│
├── tests/             # Unit and numerical tests
│
├── training/          # Training utilities
│
├── gradient_check.py  # Numerical gradient checking
├── model.py           # Sequential model implementation
├── regularization.py  # L1 and L2 regularization
├── train.py           # Training functionality
│
├── README.md
└── requirements.txt
```

---

## Example: XOR Classification

MyDL can be used to construct and train a neural network for the XOR classification problem.

```python
import numpy as np

from model import Sequential
from layers.dense import Dense
from layers.activation import ReLU, Sigmoid
from layers.dropout import Dropout
from losses.losses import BCELoss
from optimizers.sgd import SGD

# Reproducibility
np.random.seed(42)

# XOR dataset
X = np.array([
    [0, 0],
    [0, 1],
    [1, 0],
    [1, 1]
])

y = np.array([
    [0],
    [1],
    [1],
    [0]
])

# Build the neural network
model = Sequential([
    Dense(2, 4),
    ReLU(),
    Dropout(rate=0.2),
    Dense(4, 1),
    Sigmoid()
])

# Configure loss and optimizer
loss_fn = BCELoss()
optimizer = SGD(learning_rate=0.1)

# Train
model.fit(
    X,
    y,
    loss_fn,
    optimizer,
    epochs=10000
)

# Predict
predictions = model.predict(X)

print("Predictions:")
print(predictions)

print("Predicted classes:")
print((predictions >= 0.5).astype(int))
```

The experiment demonstrates how a small neural network can learn a non-linearly separable classification problem using manually implemented neural network components.

---

## Installation

Clone the repository:

```bash
git clone https://github.com/akashenguva30-cpu/MyDL.git
cd MyDL
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the XOR experiment:

```bash
python train.py
```

*Replace the example command with the actual experiment entry point if your XOR script is stored elsewhere.*

---

## Testing

MyDL uses pytest for testing its implementations.

Run the test suite:

```bash
python -m pytest -v
```

**Current test status: 147 tests passed.**

---

## Technology Stack

- **Python** — Core programming language
- **NumPy** — Numerical computation and matrix operations
- **pytest** — Testing and validation
- **Matplotlib** — Experiment visualization

---

## Motivation

Modern deep learning frameworks make it convenient to build and train neural networks, but many of their internal operations are abstracted away.

MyDL is an attempt to explore those abstractions by implementing the underlying mechanisms independently.

Through this project, I aim to develop a deeper understanding of neural network mathematics, gradient computation, optimization, normalization, regularization, and training behaviour.

---

## Project Status

MyDL is an ongoing educational project.

The library is developed incrementally through implementations, experiments, testing, and mathematical validation.

Future development will focus on expanding functionality, improving implementation robustness, and exploring additional deep learning concepts.

---

**Built to understand what happens underneath neural networks.**