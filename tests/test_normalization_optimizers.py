
import numpy as np
import pytest

from layers.batchnorm import BatchNorm
from layers.layernorm import LayerNorm
from layers.rmsnorm import RMSNorm
from layers.groupnorm import GroupNorm

from model import Sequential

from optimizers.sgd import SGD
from optimizers.momentum import Momentum
from optimizers.adam import Adam
from optimizers.adagrad import AdaGrad
from optimizers.rmsprop import RMSProp
from optimizers.adamw import AdamW
from optimizers.nesterov import Nesterov


def make_layer(layer_type):
    if layer_type == "batchnorm":
        layer = BatchNorm()
    elif layer_type == "layernorm":
        layer = LayerNorm()
    elif layer_type == "rmsnorm":
        layer = RMSNorm()
    elif layer_type == "groupnorm":
        layer = GroupNorm(num_groups=2)
    else:
        raise ValueError(f"Unknown layer type: {layer_type}")

    layer.forward(
        np.array([
            [1.0, 2.0, 3.0, 4.0],
            [4.0, 6.0, 8.0, 10.0],
        ])
    )
    return layer


def set_gradients(layer):
    layer.dgamma = np.array([1.0, -2.0, 3.0, -4.0])

    if hasattr(layer, "beta") and layer.beta is not None:
        layer.dbeta = np.array([2.0, 1.0, -1.0, -2.0])


def assert_parameters_updated(layer, original_gamma, original_beta):
    assert not np.allclose(layer.gamma, original_gamma)

    if original_beta is not None:
        assert not np.allclose(layer.beta, original_beta)


def get_original_beta(layer):
    if hasattr(layer, "beta") and layer.beta is not None:
        return layer.beta.copy()
    return None


@pytest.mark.parametrize(
    "layer_type",
    ["batchnorm", "layernorm", "rmsnorm", "groupnorm"],
)
@pytest.mark.parametrize(
    "optimizer_factory",
    [
        lambda: SGD(learning_rate=0.01),
        lambda: Momentum(learning_rate=0.01),
        lambda: Adam(learning_rate=0.01),
        lambda: AdaGrad(learning_rate=0.01),
        lambda: RMSProp(learning_rate=0.01),
        lambda: AdamW(learning_rate=0.01),
    ],
    ids=["SGD", "Momentum", "Adam", "AdaGrad", "RMSProp", "AdamW"],
)
def test_optimizer_updates_normalization_parameters(
    layer_type, optimizer_factory
):
    layer = make_layer(layer_type)
    model = Sequential([layer])
    optimizer = optimizer_factory()

    original_gamma = layer.gamma.copy()
    original_beta = get_original_beta(layer)

    set_gradients(layer)
    optimizer.step(model)

    assert_parameters_updated(layer, original_gamma, original_beta)


@pytest.mark.parametrize(
    "layer_type",
    ["batchnorm", "layernorm", "rmsnorm", "groupnorm"],
)
def test_nesterov_updates_normalization_parameters(layer_type):
    layer = make_layer(layer_type)
    model = Sequential([layer])
    optimizer = Nesterov(learning_rate=0.01)

    original_gamma = layer.gamma.copy()
    original_beta = get_original_beta(layer)

    def gradient_fn():
        set_gradients(layer)

    optimizer.step(model, gradient_fn)

    assert_parameters_updated(layer, original_gamma, original_beta)
