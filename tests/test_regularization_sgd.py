
import numpy as np
import pytest

from optimizers.sgd import SGD
from regularization import Regularization


class FakeDense:
    def __init__(self):
        self.W = np.array([[2.0]])
        self.b = np.array([1.0])
        self.dW = np.array([[0.3]])
        self.db = np.array([0.4])


class FakeModel:
    def __init__(self):
        self.layers = [FakeDense()]


def test_sgd_applies_l2_gradient_to_weights_only():
    model = FakeModel()
    optimizer = SGD(learning_rate=0.01)
    reg = Regularization("l2", strength=0.1)

    optimizer.step(model, regularization=reg)

    assert model.layers[0].W[0, 0] == pytest.approx(1.995)
    assert model.layers[0].b[0] == pytest.approx(0.996)


def test_sgd_applies_l1_gradient():
    model = FakeModel()
    model.layers[0].W[0, 0] = -2.0

    optimizer = SGD(learning_rate=0.01)
    reg = Regularization("l1", strength=0.1)

    optimizer.step(model, regularization=reg)

    assert model.layers[0].W[0, 0] == pytest.approx(-2.002)


def test_zero_strength_matches_ordinary_sgd():
    model_a = FakeModel()
    model_b = FakeModel()

    optimizer = SGD(learning_rate=0.01)
    reg = Regularization("l2", strength=0.0)

    optimizer.step(model_a)
    optimizer.step(model_b, regularization=reg)

    np.testing.assert_allclose(
        model_a.layers[0].W,
        model_b.layers[0].W
    )
    np.testing.assert_allclose(
        model_a.layers[0].b,
        model_b.layers[0].b
    )

