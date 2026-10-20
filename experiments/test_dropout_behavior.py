import sys
from pathlib import Path
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from layers.dropout import Dropout

np.random.seed(42)

X = np.array([[2.0, 4.0, 6.0, 8.0]])

layer = Dropout(rate=0.5)

outputs = []

for _ in range(10_000):
    outputs.append(layer.forward(X))

outputs = np.array(outputs)
mean_output = outputs.mean(axis=0)

print("Original input:       ", X)
print("Mean over 10,000 masks:", mean_output)
print("Absolute difference:  ", np.abs(mean_output - X))
