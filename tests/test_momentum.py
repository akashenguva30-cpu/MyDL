import numpy as np

from model import Sequential
from layers.dense import Dense
from optimizers.sgd import SGD
from optimizers.momentum import Momentum


def make_model():
    layer = Dense(2, 1)

    layer.W[:] = [[1.0], [2.0]]
    layer.b[:] = 0.5

    return Sequential([layer])


def test_first_step_matches_sgd():
    model_sgd = make_model()
    model_momentum = make_model()

    dW = np.array([[2.0], [-3.0]])
    db = np.array([4.0])

    model_sgd.layers[0].dW = dW.copy()
    model_sgd.layers[0].db = db.copy()

    model_momentum.layers[0].dW = dW.copy()
    model_momentum.layers[0].db = db.copy()

    SGD(learning_rate=0.1).step(model_sgd)
    Momentum(learning_rate=0.1, beta=0.9).step(model_momentum)

    np.testing.assert_allclose(
        model_momentum.layers[0].W,
        model_sgd.layers[0].W
    )
    np.testing.assert_allclose(
        model_momentum.layers[0].b,
        model_sgd.layers[0].b
    )


def test_momentum_accumulates_gradients():
    model = make_model()
    layer = model.layers[0]
    optimizer = Momentum(learning_rate=0.1, beta=0.9)

    layer.dW = np.array([[2.0], [2.0]])
    layer.db = np.array([2.0])
    optimizer.step(model)

    layer.dW = np.array([[2.0], [2.0]])
    layer.db = np.array([2.0])
    optimizer.step(model)

    # v1 = 2.0; v2 = 0.9 * 2.0 + 2.0 = 3.8
    np.testing.assert_allclose(layer.W, [[0.42], [1.42]])
    np.testing.assert_allclose(layer.b, [-0.08])


def test_reversed_gradient_reduces_velocity():
    model = make_model()
    layer = model.layers[0]
    optimizer = Momentum(learning_rate=0.1, beta=0.9)

    layer.dW = np.array([[2.0], [2.0]])
    layer.db = np.array([2.0])
    optimizer.step(model)

    layer.dW = np.array([[-1.0], [-1.0]])
    layer.db = np.array([-1.0])
    optimizer.step(model)

    # v2 = 0.9 * 2.0 - 1.0 = 0.8
    np.testing.assert_allclose(
        optimizer.velocities[0]["W"],
        [[0.8], [0.8]]
    )
    np.testing.assert_allclose(
        optimizer.velocities[0]["b"],
        [0.8]
    )


def test_invalid_hyperparameters():
    try:
        Momentum(learning_rate=0)
    except ValueError:
        pass
    else:
        raise AssertionError("Expected invalid learning rate to fail")

    try:
        Momentum(beta=1)
    except ValueError:
        pass
    else:
        raise AssertionError("Expected invalid beta to fail")


from layers.batchnorm import BatchNorm


def test_momentum_updates_batchnorm_parameters():
    bn = BatchNorm()
    bn.forward(np.array([
        [1.0, 2.0],
        [3.0, 4.0],
        [5.0, 6.0],
    ]))

    model = Sequential([bn])
    optimizer = Momentum(learning_rate=0.1, beta=0.9)

    bn.dgamma = np.array([2.0, -3.0])
    bn.dbeta = np.array([4.0, 5.0])

    optimizer.step(model)

    np.testing.assert_allclose(bn.gamma, [0.8, 1.3])
    np.testing.assert_allclose(bn.beta, [-0.4, -0.5])

    np.testing.assert_allclose(
        optimizer.velocities[0]["gamma"], [2.0, -3.0]
    )
    np.testing.assert_allclose(
        optimizer.velocities[0]["beta"], [4.0, 5.0]
    )
