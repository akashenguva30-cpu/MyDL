import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np

from layers.batchnorm import BatchNorm


def test_initialization_on_first_forward():
    bn = BatchNorm()

    X = np.random.randn(8, 3)
    output = bn.forward(X)

    assert output.shape == (8, 3)
    assert bn.gamma.shape == (3,)
    assert bn.beta.shape == (3,)
    assert np.allclose(bn.gamma, 1.0)
    assert np.allclose(bn.beta, 0.0)


def test_training_output_has_zero_mean_and_unit_variance():
    np.random.seed(42)

    bn = BatchNorm()
    X = np.random.randn(32, 4) * 5 + 10

    output = bn.forward(X)

    assert np.allclose(np.mean(output, axis=0), 0.0, atol=1e-7)
    assert np.allclose(np.var(output, axis=0), 1.0, atol=1e-4)


def test_running_statistics_update_during_training():
    bn = BatchNorm(momentum=0.9)
    X = np.array([
        [2.0, 4.0],
        [4.0, 8.0],
        [6.0, 12.0],
    ])

    bn.forward(X)

    assert np.allclose(bn.running_mean, [0.4, 0.8])
    assert np.allclose(bn.running_var, [1.16666667, 1.96666667])


def test_inference_uses_running_statistics_without_updating_them():
    bn = BatchNorm()
    bn.forward(np.array([
        [1.0, 2.0],
        [3.0, 6.0],
        [5.0, 10.0],
    ]))

    running_mean = bn.running_mean.copy()
    running_var = bn.running_var.copy()

    bn.training = False
    X = np.array([[100.0, 200.0]])

    output = bn.forward(X)

    expected = (
        (X - running_mean)
        / np.sqrt(running_var + bn.epsilon)
    )

    assert np.allclose(output, expected)
    assert np.array_equal(bn.running_mean, running_mean)
    assert np.array_equal(bn.running_var, running_var)

def test_backward_gradient_shapes():
    np.random.seed(42)

    bn = BatchNorm()
    X = np.random.randn(5, 3)
    grad_output = np.random.randn(5, 3)

    bn.forward(X)
    grad_input = bn.backward(grad_output)

    assert grad_input.shape == X.shape
    assert bn.dgamma.shape == (3,)
    assert bn.dbeta.shape == (3,)


def test_gamma_and_beta_gradients():
    np.random.seed(42)

    bn = BatchNorm()
    X = np.random.randn(6, 3)
    grad_output = np.random.randn(6, 3)

    bn.forward(X)
    bn.backward(grad_output)

    expected_dgamma = np.sum(
        grad_output * bn.X_hat, axis=0
    )
    expected_dbeta = np.sum(grad_output, axis=0)

    assert np.allclose(bn.dgamma, expected_dgamma)
    assert np.allclose(bn.dbeta, expected_dbeta)


def test_input_gradient_matches_numerical_gradient():
    np.random.seed(42)

    bn = BatchNorm()
    X = np.random.randn(4, 3)
    grad_output = np.random.randn(4, 3)
    h = 1e-5

    bn.forward(X)
    analytical_grad = bn.backward(grad_output).copy()

    numerical_grad = np.zeros_like(X)

    # Freeze running statistics so each perturbation is independent.
    running_mean = bn.running_mean.copy()
    running_var = bn.running_var.copy()

    def objective(X_value):
        bn.training = True
        bn.running_mean = running_mean.copy()
        bn.running_var = running_var.copy()

        output = bn.forward(X_value)
        return np.sum(output * grad_output)

    for i in range(X.shape[0]):
        for j in range(X.shape[1]):
            X_plus = X.copy()
            X_minus = X.copy()

            X_plus[i, j] += h
            X_minus[i, j] -= h

            numerical_grad[i, j] = (
                objective(X_plus) - objective(X_minus)
            ) / (2 * h)

    assert np.allclose(
        analytical_grad, numerical_grad, atol=1e-5, rtol=1e-4
    )
