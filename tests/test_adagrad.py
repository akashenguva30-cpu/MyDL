import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np

from optimizers.adagrad import AdaGrad


class DummyLayer:
    def __init__(self):
        self.W = np.array([[1.0, 2.0]])
        self.b = np.array([1.0])

        self.dW = np.array([[2.0, 4.0]])
        self.db = np.array([3.0])


class DummyModel:
    def __init__(self):
        self.layers = [DummyLayer()]


def test_accumulators_initialize_correctly():
    model = DummyModel()
    optimizer = AdaGrad(learning_rate=0.1)

    optimizer.step(model)

    state = optimizer.accumulators[0]

    np.testing.assert_allclose(
        state["W"], [[4.0, 16.0]]
    )
    np.testing.assert_allclose(
        state["b"], [9.0]
    )

    assert state["W"].shape == model.layers[0].W.shape
    assert state["b"].shape == model.layers[0].b.shape


def test_parameters_update_using_adagrad():
    model = DummyModel()
    optimizer = AdaGrad(learning_rate=0.1)

    optimizer.step(model)

    layer = model.layers[0]

    expected_W = np.array([
        [1.0 - 0.1, 2.0 - 0.1]
    ])
    expected_b = np.array([0.9])

    np.testing.assert_allclose(layer.W, expected_W, atol=1e-7)
    np.testing.assert_allclose(layer.b, expected_b, atol=1e-7)


def test_accumulated_gradients_persist():
    model = DummyModel()
    optimizer = AdaGrad(learning_rate=0.1)

    optimizer.step(model)

    first_W = model.layers[0].W.copy()
    first_accumulator = optimizer.accumulators[0]["W"].copy()

    # Apply another optimization step with the same gradients.
    optimizer.step(model)

    state = optimizer.accumulators[0]

    np.testing.assert_allclose(
        state["W"], first_accumulator + np.array([[4.0, 16.0]])
    )

    assert not np.allclose(model.layers[0].W, first_W)


def test_accumulators_handle_interleaved_activation_layers():
    model = DummyModel()

    # Simulate Dense -> ReLU -> Dense -> Sigmoid.
    model.layers = [
        DummyLayer(),
        object(),
        DummyLayer(),
        object(),
    ]

    optimizer = AdaGrad(learning_rate=0.1)
    optimizer.step(model)

    assert optimizer.accumulators[0] is not None
    assert optimizer.accumulators[1] is None
    assert optimizer.accumulators[2] is not None
    assert optimizer.accumulators[3] is None

    np.testing.assert_allclose(
        optimizer.accumulators[0]["W"],
        [[4.0, 16.0]],
    )
    np.testing.assert_allclose(
        optimizer.accumulators[2]["W"],
        [[4.0, 16.0]],
    )
