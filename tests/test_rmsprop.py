import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np

from optimizers.rmsprop import RMSProp


class DummyLayer:
    def __init__(self, W, b, dW, db):
        self.W = np.array(W, dtype=float)
        self.b = np.array(b, dtype=float)
        self.dW = np.array(dW, dtype=float)
        self.db = np.array(db, dtype=float)


class DummyActivation:
    pass


class DummyModel:
    def __init__(self, layers):
        self.layers = layers


def test_rmsprop_updates_moving_average():
    layer = DummyLayer(
        W=[[1.0]],
        b=[1.0],
        dW=[[2.0]],
        db=[2.0],
    )
    model = DummyModel([layer])
    optimizer = RMSProp(learning_rate=0.1, beta=0.9)

    optimizer.step(model)

    state = optimizer.accumulators[0]

    np.testing.assert_allclose(state["W"], [[0.4]])
    np.testing.assert_allclose(state["b"], [0.4])


def test_rmsprop_updates_parameters_correctly():
    layer = DummyLayer(
        W=[[1.0]],
        b=[1.0],
        dW=[[2.0]],
        db=[2.0],
    )
    model = DummyModel([layer])
    optimizer = RMSProp(learning_rate=0.1, beta=0.9)

    optimizer.step(model)

    expected_update = 0.1 * 2.0 / (np.sqrt(0.4) + 1e-8)

    np.testing.assert_allclose(layer.W, [[1.0 - expected_update]])
    np.testing.assert_allclose(layer.b, [1.0 - expected_update])


def test_rmsprop_state_persists_between_steps():
    layer = DummyLayer(
        W=[[1.0]],
        b=[1.0],
        dW=[[2.0]],
        db=[2.0],
    )
    model = DummyModel([layer])
    optimizer = RMSProp(learning_rate=0.1, beta=0.9)

    optimizer.step(model)
    optimizer.step(model)

    # v_2 = 0.9 * 0.4 + 0.1 * 4 = 0.76
    state = optimizer.accumulators[0]

    np.testing.assert_allclose(state["W"], [[0.76]])
    np.testing.assert_allclose(state["b"], [0.76])


def test_rmsprop_state_aligns_with_activation_layers():
    dense1 = DummyLayer(
        W=[[1.0]],
        b=[1.0],
        dW=[[1.0]],
        db=[1.0],
    )
    activation = DummyActivation()
    dense2 = DummyLayer(
        W=[[2.0]],
        b=[2.0],
        dW=[[2.0]],
        db=[2.0],
    )

    model = DummyModel([dense1, activation, dense2])
    optimizer = RMSProp(learning_rate=0.1, beta=0.9)

    optimizer.step(model)

    assert optimizer.accumulators[0] is not None
    assert optimizer.accumulators[1] is None
    assert optimizer.accumulators[2] is not None

    np.testing.assert_allclose(
        optimizer.accumulators[0]["W"], [[0.1]]
    )
    np.testing.assert_allclose(
        optimizer.accumulators[2]["W"], [[0.4]]
    )
