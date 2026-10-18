import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np

from optimizers.adam import Adam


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


def test_adam_updates_first_and_second_moments():
    layer = DummyLayer(
        W=[[1.0]], b=[1.0],
        dW=[[4.0]], db=[4.0],
    )
    model = DummyModel([layer])
    optimizer = Adam(learning_rate=0.1)

    optimizer.step(model)

    m = optimizer.first_moments[0]
    v = optimizer.second_moments[0]

    np.testing.assert_allclose(m["W"], [[0.4]])
    np.testing.assert_allclose(m["b"], [0.4])
    np.testing.assert_allclose(v["W"], [[0.016]])
    np.testing.assert_allclose(v["b"], [0.016])


def test_adam_bias_correction_and_parameter_update():
    layer = DummyLayer(
        W=[[10.0]], b=[10.0],
        dW=[[4.0]], db=[4.0],
    )
    model = DummyModel([layer])
    optimizer = Adam(learning_rate=0.1)

    optimizer.step(model)

    # On the first step, bias correction gives m_hat=4 and v_hat=16.
    expected = 10.0 - 0.1 * 4.0 / (np.sqrt(16.0) + 1e-8)

    np.testing.assert_allclose(layer.W, [[expected]])
    np.testing.assert_allclose(layer.b, [expected])


def test_adam_state_persists_between_steps():
    layer = DummyLayer(
        W=[[1.0]], b=[1.0],
        dW=[[4.0]], db=[4.0],
    )
    model = DummyModel([layer])
    optimizer = Adam()

    optimizer.step(model)
    optimizer.step(model)

    # With the same gradient, the second moments continue accumulating
    # through the exponential moving average.
    m = optimizer.first_moments[0]
    v = optimizer.second_moments[0]

    np.testing.assert_allclose(m["W"], [[0.76]])
    np.testing.assert_allclose(v["W"], [[0.031984]])
    assert optimizer.t == 2


def test_adam_state_aligns_with_activation_layers():
    dense1 = DummyLayer(
        W=[[1.0]], b=[1.0],
        dW=[[1.0]], db=[1.0],
    )
    activation = DummyActivation()
    dense2 = DummyLayer(
        W=[[2.0]], b=[2.0],
        dW=[[2.0]], db=[2.0],
    )

    model = DummyModel([dense1, activation, dense2])
    optimizer = Adam()

    optimizer.step(model)

    assert optimizer.first_moments[0] is not None
    assert optimizer.first_moments[1] is None
    assert optimizer.first_moments[2] is not None

    np.testing.assert_allclose(
        optimizer.first_moments[0]["W"], [[0.1]]
    )
    np.testing.assert_allclose(
        optimizer.first_moments[2]["W"], [[0.2]]
    )
