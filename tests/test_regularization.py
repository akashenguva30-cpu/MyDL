import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pytest

from regularization import Regularization


class FakeDense:
    def __init__(self, W):
        self.W = np.array(W, dtype=float)


class FakeModel:
    def __init__(self, *layers):
        self.layers = list(layers)


def test_l2_penalty():
    model = FakeModel(FakeDense([[2.0, -3.0]]))
    reg = Regularization("l2", strength=0.1)

    assert reg.penalty(model) == pytest.approx(0.65)


def test_l1_penalty():
    model = FakeModel(FakeDense([[2.0, -3.0]]))
    reg = Regularization("l1", strength=0.1)

    assert reg.penalty(model) == pytest.approx(0.5)


def test_l2_gradient():
    reg = Regularization("l2", strength=0.1)
    W = np.array([[2.0, -3.0]])

    np.testing.assert_allclose(
        reg.gradient(W),
        [[0.2, -0.3]]
    )


def test_l1_gradient():
    reg = Regularization("l1", strength=0.1)
    W = np.array([[2.0, -3.0, 0.0]])

    np.testing.assert_allclose(
        reg.gradient(W),
        [[0.1, -0.1, 0.0]]
    )


def test_zero_strength():
    model = FakeModel(FakeDense([[2.0, -3.0]]))
    reg = Regularization("l2", strength=0.0)

    assert reg.penalty(model) == 0.0
    np.testing.assert_array_equal(
        reg.gradient(model.layers[0].W),
        np.zeros((1, 2))
    )


def test_invalid_method():
    with pytest.raises(ValueError):
        Regularization("l3", strength=0.1)


def test_negative_strength():
    with pytest.raises(ValueError):
        Regularization("l2", strength=-0.1)
