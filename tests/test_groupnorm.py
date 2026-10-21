
import numpy as np
import pytest

from layers.groupnorm import GroupNorm
from model import Sequential
from optimizers.sgd import SGD
from optimizers.adam import Adam


def test_output_shape():
    X = np.arange(16.0).reshape(2, 8)
    layer = GroupNorm(num_groups=4)

    output = layer.forward(X)

    assert output.shape == X.shape
    np.testing.assert_array_equal(layer.gamma, np.ones(8))
    np.testing.assert_array_equal(layer.beta, np.zeros(8))


def test_each_group_is_normalized_independently():
    X = np.array([[1., 3., 10., 14.]])
    layer = GroupNorm(num_groups=2, epsilon=1e-8)

    output = layer.forward(X)

    expected = np.array([[-1., 1., -1., 1.]])
    np.testing.assert_allclose(output, expected, atol=1e-5)


def test_samples_are_independent():
    X = np.array([[1., 3., 5., 7.],
                  [2., 4., 6., 8.]])
    layer = GroupNorm(num_groups=2)

    original = layer.forward(X).copy()
    X_changed = X.copy()
    X_changed[1] += 1000

    changed = layer.forward(X_changed)

    np.testing.assert_allclose(original[0], changed[0])


def test_backward_shapes_and_parameter_gradients():
    X = np.array([[1., 2., 4., 8.],
                  [2., 5., 7., 9.]])
    upstream = np.ones_like(X)

    layer = GroupNorm(num_groups=2)
    layer.forward(X)
    grad_input = layer.backward(upstream)

    assert grad_input.shape == X.shape
    assert layer.dgamma.shape == (4,)
    assert layer.dbeta.shape == (4,)

    np.testing.assert_allclose(layer.dbeta, np.array([2., 2., 2., 2.]))


def test_input_gradient_matches_numerical_gradient():
    X = np.array([[0.7, -1.2, 2.0, 0.4]])
    upstream = np.array([[0.3, -0.5, 0.8, 0.2]])

    layer = GroupNorm(num_groups=2, epsilon=1e-5)
    layer.forward(X)
    analytical = layer.backward(upstream).copy()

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


@pytest.mark.parametrize("num_groups", [0, -1, 1.5])
def test_invalid_num_groups(num_groups):
    with pytest.raises(ValueError):
        GroupNorm(num_groups=num_groups)


def test_feature_count_must_be_divisible_by_groups():
    layer = GroupNorm(num_groups=3)

    with pytest.raises(ValueError):
        layer.forward(np.ones((2, 4)))


def test_invalid_dimensions_and_empty_input():
    layer = GroupNorm(num_groups=2)

    with pytest.raises(ValueError):
        layer.forward(np.ones(4))

    with pytest.raises(ValueError):
        layer.forward(np.empty((0, 4)))


@pytest.mark.parametrize(
    "optimizer",
    [SGD(learning_rate=0.01), Adam(learning_rate=0.01)],
)
def test_optimizer_updates_groupnorm_parameters(optimizer):
    layer = GroupNorm(num_groups=2)
    layer.forward(np.array([[1., 2., 3., 4.],
                            [5., 6., 7., 8.]]))

    model = Sequential([layer])
    original_gamma = layer.gamma.copy()
    original_beta = layer.beta.copy()

    layer.dgamma = np.array([1., -2., 3., -4.])
    layer.dbeta = np.array([2., 1., -1., -2.])

    optimizer.step(model)

    assert not np.allclose(layer.gamma, original_gamma)
    assert not np.allclose(layer.beta, original_beta)
