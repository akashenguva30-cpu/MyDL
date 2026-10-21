
import numpy as np
import pytest

from layers.layernorm import LayerNorm


def test_initialization_and_output_shape():
    ln = LayerNorm()
    X = np.random.randn(8, 4)

    output = ln.forward(X)

    assert output.shape == X.shape
    np.testing.assert_allclose(ln.gamma, np.ones(4))
    np.testing.assert_allclose(ln.beta, np.zeros(4))


def test_each_sample_is_normalized_independently():
    np.random.seed(42)
    ln = LayerNorm()

    X = np.random.randn(8, 4) * 5 + 10
    output = ln.forward(X)

    np.testing.assert_allclose(
        output.mean(axis=1), np.zeros(8), atol=1e-7
    )
    np.testing.assert_allclose(
        output.var(axis=1), np.ones(8), atol=1e-4
    )


def test_samples_are_independent():
    np.random.seed(42)
    ln = LayerNorm()

    X = np.random.randn(4, 3)
    output_before = ln.forward(X).copy()

    X_changed = X.copy()
    X_changed[1] += 100
    output_after = ln.forward(X_changed)

    np.testing.assert_allclose(output_before[0], output_after[0])
    np.testing.assert_allclose(output_before[2], output_after[2])


def test_backward_gradient_shapes_and_parameters():
    np.random.seed(42)
    ln = LayerNorm()

    X = np.random.randn(5, 3)
    grad_output = np.random.randn(5, 3)

    ln.forward(X)
    grad_input = ln.backward(grad_output)

    assert grad_input.shape == X.shape
    assert ln.dgamma.shape == (3,)
    assert ln.dbeta.shape == (3,)

    np.testing.assert_allclose(
        ln.dgamma, np.sum(grad_output * ln.X_hat, axis=0)
    )
    np.testing.assert_allclose(
        ln.dbeta, np.sum(grad_output, axis=0)
    )


def test_input_gradient_matches_numerical_gradient():
    np.random.seed(42)

    ln = LayerNorm()
    X = np.random.randn(3, 4)
    grad_output = np.random.randn(3, 4)
    h = 1e-5

    ln.forward(X)
    analytical = ln.backward(grad_output).copy()

    numerical = np.zeros_like(X)

    def objective(X_value):
        return np.sum(ln.forward(X_value) * grad_output)

    for i in range(X.shape[0]):
        for j in range(X.shape[1]):
            X_plus = X.copy()
            X_minus = X.copy()
            X_plus[i, j] += h
            X_minus[i, j] -= h

            numerical[i, j] = (
                objective(X_plus) - objective(X_minus)
            ) / (2 * h)

    np.testing.assert_allclose(
        analytical, numerical, atol=1e-5, rtol=1e-4
    )


def test_invalid_epsilon():
    with pytest.raises(ValueError):
        LayerNorm(epsilon=0)

    with pytest.raises(ValueError):
        LayerNorm(epsilon=-1)


def test_invalid_input_dimensions():
    ln = LayerNorm()

    with pytest.raises(ValueError):
        ln.forward(np.array([1.0, 2.0, 3.0]))

    with pytest.raises(ValueError):
        ln.forward(np.empty((0, 3)))


def test_feature_count_cannot_change():
    ln = LayerNorm()
    ln.forward(np.ones((2, 3)))

    with pytest.raises(ValueError):
        ln.forward(np.ones((2, 4)))
