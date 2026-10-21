
import numpy as np
import pytest

from model import Sequential
from layers.layernorm import LayerNorm
from optimizers.sgd import SGD
from optimizers.momentum import Momentum
from optimizers.adam import Adam
from optimizers.adagrad import AdaGrad
from optimizers.rmsprop import RMSProp
from optimizers.adamw import AdamW
from optimizers.nesterov import Nesterov


@pytest.mark.parametrize(
    "optimizer",
    [
        SGD(learning_rate=0.01),
        Momentum(learning_rate=0.01),
        Adam(learning_rate=0.01),
        AdaGrad(learning_rate=0.01),
        RMSProp(learning_rate=0.01),
        AdamW(learning_rate=0.01),
    ],
)
def test_optimizer_updates_layernorm_parameters(optimizer):
    ln = LayerNorm()
    ln.forward(np.array([
        [1.0, 2.0, 3.0],
        [4.0, 6.0, 8.0],
    ]))

    model = Sequential([ln])

    original_gamma = ln.gamma.copy()
    original_beta = ln.beta.copy()

    ln.dgamma = np.array([1.0, -2.0, 3.0])
    ln.dbeta = np.array([2.0, 1.0, -1.0])

    optimizer.step(model)

    assert not np.allclose(ln.gamma, original_gamma)
    assert not np.allclose(ln.beta, original_beta)


def test_nesterov_updates_layernorm_parameters():
    ln = LayerNorm()
    ln.forward(np.array([
        [1.0, 2.0, 3.0],
        [4.0, 6.0, 8.0],
    ]))

    model = Sequential([ln])
    optimizer = Nesterov(learning_rate=0.01)

    original_gamma = ln.gamma.copy()
    original_beta = ln.beta.copy()

    def gradient_fn():
        ln.dgamma = np.array([1.0, -2.0, 3.0])
        ln.dbeta = np.array([2.0, 1.0, -1.0])

    optimizer.step(model, gradient_fn)

    assert not np.allclose(ln.gamma, original_gamma)
    assert not np.allclose(ln.beta, original_beta)
