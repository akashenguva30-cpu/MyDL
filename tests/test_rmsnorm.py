
import numpy as np
import pytest

from layers.rmsnorm import RMSNorm


def test_output_shape_and_initialization():
    X = np.array([[1.0, 2.0, 3.0],
                  [4.0, 5.0, 6.0]])

    layer = RMSNorm()
    output = layer.forward(X)

    assert output.shape == X.shape
    np.testing.assert_array_equal(layer.gamma, np.ones(3))


def test_output_matches_manual_calculation():
    X = np.array([[2.0, 4.0]])

    layer = RMSNorm(epsilon=1e-8)
    output = layer.forward(X)

    expected = X / np.sqrt(np.mean(X ** 2, axis=1, keepdims=True) + 1e-8)

    np.testing.assert_allclose(output, expected)


def test_backward_matches_numerical_gradient():
    X = np.array([[0.7, -1.2, 2.0]])
    upstream = np.array([[0.3, -0.5, 0.8]])

    layer = RMSNorm(epsilon=1e-5)
    layer.forward(X)
    analytical = layer.backward(upstream)

    numerical = np.zeros_like(X)
    h = 1e-6

    for index in np.ndindex(X.shape):
        original = X[index]

        X[index] = original + h
        plus = np.sum(layer.forward(X) * upstream)

        X[index] = original - h
        minus = np.sum(layer.forward(X) * upstream)

        X[index] = original
        numerical[index] = (plus - minus) / (2 * h)

    np.testing.assert_allclose(
        analytical, numerical, rtol=1e-5, atol=1e-6
    )


def test_gamma_gradient():
    X = np.array([[1.0, 2.0, 3.0],
                  [2.0, 4.0, 6.0]])
    upstream = np.array([[0.1, 0.2, 0.3],
                         [0.4, 0.5, 0.6]])

    layer = RMSNorm()
    layer.forward(X)
    layer.backward(upstream)

    expected = np.sum(upstream * layer.X_hat, axis=0)
    np.testing.assert_allclose(layer.dgamma, expected)


def test_invalid_epsilon():
    with pytest.raises(ValueError):
        RMSNorm(epsilon=0)


def test_invalid_input_dimensions():
    layer = RMSNorm()

    with pytest.raises(ValueError):
        layer.forward(np.array([1.0, 2.0]))

    with pytest.raises(ValueError):
        layer.forward(np.empty((0, 3)))
