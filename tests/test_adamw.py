import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from model import Sequential
from layers.dense import Dense
from optimizers.adamw import AdamW


def make_model():
    return Sequential([Dense(2, 1)])


def test_adamw_updates_first_and_second_moments():
    model = make_model()
    layer = model.layers[0]

    layer.dW = np.array([[2.0], [-3.0]])
    layer.db = np.array([1.0])

    optimizer = AdamW(
        learning_rate=0.01,
        beta1=0.9,
        beta2=0.99,
        weight_decay=0.0,
    )
    optimizer.step(model)

    m = optimizer.first_moments[0]
    v = optimizer.second_moments[0]

    np.testing.assert_allclose(m["W"], 0.1 * layer.dW)
    np.testing.assert_allclose(m["b"], 0.1 * layer.db)

    np.testing.assert_allclose(v["W"], 0.01 * layer.dW**2)
    np.testing.assert_allclose(v["b"], 0.01 * layer.db**2)


def test_adamw_decays_weights_but_not_biases():
    model = make_model()
    layer = model.layers[0]

    layer.W = np.array([[2.0, -4.0]])
    layer.b = np.array([[3.0]])

    original_W = layer.W.copy()
    original_b = layer.b.copy()

    layer.dW = np.zeros_like(layer.W)
    layer.db = np.zeros_like(layer.b)

    optimizer = AdamW(
        learning_rate=0.1,
        weight_decay=0.2,
    )
    optimizer.step(model)

    expected_W = original_W * (1 - 0.1 * 0.2)

    np.testing.assert_allclose(layer.W, expected_W)
    np.testing.assert_allclose(layer.b, original_b)


def test_adamw_moments_exclude_weight_decay():
    model = make_model()
    layer = model.layers[0]

    layer.W = np.array([[2.0, -4.0]])
    layer.dW = np.array([[1.0, 2.0]])
    layer.db = np.zeros_like(layer.b)

    optimizer = AdamW(
        learning_rate=0.01,
        beta1=0.9,
        beta2=0.99,
        weight_decay=0.5,
    )
    optimizer.step(model)

    expected_m = (1 - optimizer.beta1) * layer.dW
    expected_v = (1 - optimizer.beta2) * layer.dW**2

    np.testing.assert_allclose(
        optimizer.first_moments[0]["W"], expected_m
    )
    np.testing.assert_allclose(
        optimizer.second_moments[0]["W"], expected_v
    )


def test_adamw_state_persists_between_steps():
    model = make_model()
    layer = model.layers[0]

    layer.dW = np.ones_like(layer.W)
    layer.db = np.ones_like(layer.b)

    optimizer = AdamW()

    optimizer.step(model)
    first_moment = optimizer.first_moments[0]["W"].copy()

    optimizer.step(model)

    assert optimizer.t == 2
    assert optimizer.first_moments[0] is not None
    assert not np.array_equal(
        optimizer.first_moments[0]["W"],
        first_moment,
    )
