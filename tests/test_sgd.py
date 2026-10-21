
import numpy as np

from model import Sequential
from layers.dense import Dense
from optimizers.sgd import SGD


def make_model():
    layer = Dense(2, 1)
    layer.W[:] = [[1.0], [2.0]]
    layer.b[:] = [0.5]
    return Sequential([layer])


def test_sgd_updates_weights_and_biases():
    model = make_model()
    layer = model.layers[0]

    layer.dW = np.array([[2.0], [-3.0]])
    layer.db = np.array([4.0])

    SGD(learning_rate=0.1).step(model)

    np.testing.assert_allclose(layer.W, [[0.8], [2.3]])
    np.testing.assert_allclose(layer.b, [0.1])


def test_sgd_applies_regularization_to_weights():
    model = make_model()
    layer = model.layers[0]

    layer.dW = np.array([[2.0], [-3.0]])
    layer.db = np.array([4.0])

    class L2Regularization:
        def gradient(self, W):
            return 0.5 * W

    SGD(learning_rate=0.1).step(
        model, regularization=L2Regularization()
    )

    expected_W = np.array([[1.0], [2.0]]) - 0.1 * (
        np.array([[2.0], [-3.0]])
        + 0.5 * np.array([[1.0], [2.0]])
    )

    np.testing.assert_allclose(layer.W, expected_W)
    # Regularization must not be applied to the bias.
    np.testing.assert_allclose(layer.b, [0.1])


def test_sgd_leaves_non_trainable_layers_unchanged():
    class Activation:
        pass

    model = make_model()
    model.layers.insert(0, Activation())

    dense = model.layers[1]
    dense.dW = np.ones_like(dense.W)
    dense.db = np.ones_like(dense.b)

    SGD(learning_rate=0.01).step(model)

    np.testing.assert_allclose(
        dense.W, np.array([[1.0], [2.0]]) - 0.01
    )
    np.testing.assert_allclose(dense.b, [0.49])


from layers.batchnorm import BatchNorm


def test_sgd_updates_batchnorm_parameters():
    bn = BatchNorm()
    bn.forward(np.array([
        [1.0, 2.0],
        [3.0, 4.0],
        [5.0, 6.0],
    ]))

    model = Sequential([bn])

    bn.dgamma = np.array([2.0, -3.0])
    bn.dbeta = np.array([4.0, 5.0])

    SGD(learning_rate=0.1).step(model)

    np.testing.assert_allclose(bn.gamma, [0.8, 1.3])
    np.testing.assert_allclose(bn.beta, [-0.4, -0.5])
