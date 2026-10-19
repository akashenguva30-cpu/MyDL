import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from layers.dense import Dense


def test_xavier_uniform_shape():
    layer = Dense(64, 32, init="xavier_uniform")
    assert layer.W.shape == (64, 32)


def test_xavier_uniform_bounds():
    layer = Dense(64, 32, init="xavier_uniform")
    limit = np.sqrt(6 / (64 + 32))

    assert np.all(layer.W >= -limit)
    assert np.all(layer.W <= limit)


def test_xavier_uniform_variance():
    np.random.seed(42)

    layer = Dense(1000, 1000, init="xavier_uniform")
    expected_variance = 2 / (1000 + 1000)

    assert np.isclose(
        np.var(layer.W),
        expected_variance,
        rtol=0.1,
    )


def test_invalid_initialization():
    try:
        Dense(4, 3, init="invalid")
        assert False, "Expected ValueError"
    except ValueError:
        pass
