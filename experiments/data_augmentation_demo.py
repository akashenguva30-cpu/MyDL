
import numpy as np

np.random.seed(42)

# A tiny synthetic dataset: 2 features per example.
X = np.array([
    [1.0, 2.0],
    [2.0, 3.0],
    [3.0, 4.0],
])

y = np.array([0, 1, 1])

print("Original training data:")
print(X)
print("Labels:", y)

# Small noise creates perturbed feature examples.
noise = np.random.normal(
    loc=0.0,
    scale=0.1,
    size=X.shape,
)

X_augmented = X + noise

print("\nAugmented training data:")
print(X_augmented)

# Labels remain the same because this example assumes
# small perturbations do not change the class.
print("Augmented labels:", y)

print("\nOriginal shape:", X.shape)
print("Augmented shape:", X_augmented.shape)
