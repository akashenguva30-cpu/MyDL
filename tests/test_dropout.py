
import numpy as np
import pytest

from layers.dropout import Dropout


def test_dropout_inference_returns_input_unchanged():
    layer = Dropout(rate=0.5)
    layer.training = False

    X = np.array([[1.0, 2.0, 3.0]])
    output = layer.forward(X)

    np.testing.assert_array_equal(output, X)


def test_dropout_zero_rate_returns_input_unchanged():
    layer = Dropout(rate=0.0)
    X = np.array([[1.0, 2.0, 3.0]])

    output = layer.forward(X)

    np.testing.assert_array_equal(output, X)


def test_dropout_training_uses_only_zero_or_scaled_values():
    layer = Dropout(rate=0.5)
    X = np.ones((100, 100))

    output = layer.forward(X)

    assert np.all(np.isin(output, [0.0, 2.0]))


def test_dropout_backward_uses_same_mask():
    layer = Dropout(rate=0.5)
    X = np.ones((100, 100))

    layer.forward(X)
    grad = np.ones_like(X)
    grad_input = layer.backward(grad)

    np.testing.assert_array_equal(
        grad_input, layer.mask
    )


def test_dropout_rate_must_be_valid():
    with pytest.raises(ValueError):
        Dropout(rate=1.0)

    with pytest.raises(ValueError):
        Dropout(rate=-0.1)
