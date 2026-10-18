import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import math
import pytest

from optimizers.lr_schedules import (
    StepDecay,
    ExponentialDecay,
    CosineDecay,
    LinearWarmup,
)


def test_step_decay_boundaries():
    schedule = StepDecay(initial_lr=0.1, gamma=0.5, step_size=100)

    assert schedule.get_lr(0) == pytest.approx(0.1)
    assert schedule.get_lr(99) == pytest.approx(0.1)
    assert schedule.get_lr(100) == pytest.approx(0.05)
    assert schedule.get_lr(200) == pytest.approx(0.025)


def test_exponential_decay():
    schedule = ExponentialDecay(initial_lr=0.1, gamma=0.9)

    assert schedule.get_lr(0) == pytest.approx(0.1)
    assert schedule.get_lr(1) == pytest.approx(0.09)
    assert schedule.get_lr(2) == pytest.approx(0.081)


def test_cosine_decay_endpoints_and_midpoint():
    schedule = CosineDecay(
        initial_lr=0.1,
        min_lr=0.001,
        total_steps=100,
    )

    assert schedule.get_lr(0) == pytest.approx(0.1)
    assert schedule.get_lr(50) == pytest.approx(0.0505)
    assert schedule.get_lr(100) == pytest.approx(0.001)
    assert schedule.get_lr(150) == pytest.approx(0.001)


def test_linear_warmup():
    schedule = LinearWarmup(
        start_lr=0.0001,
        peak_lr=0.001,
        warmup_steps=1000,
    )

    assert schedule.get_lr(0) == pytest.approx(0.0001)
    assert schedule.get_lr(500) == pytest.approx(0.00055)
    assert schedule.get_lr(1000) == pytest.approx(0.001)
    assert schedule.get_lr(1500) == pytest.approx(0.001)


@pytest.mark.parametrize(
    "factory",
    [
        lambda: StepDecay(initial_lr=0, gamma=0.5, step_size=10),
        lambda: StepDecay(initial_lr=0.1, gamma=1.0, step_size=10),
        lambda: StepDecay(initial_lr=0.1, gamma=0.5, step_size=0),
        lambda: ExponentialDecay(initial_lr=0.1, gamma=0),
        lambda: CosineDecay(initial_lr=0.1, min_lr=0.2, total_steps=100),
        lambda: CosineDecay(initial_lr=0.1, min_lr=0.001, total_steps=0),
        lambda: LinearWarmup(start_lr=0.001, peak_lr=0.0001, warmup_steps=100),
        lambda: LinearWarmup(start_lr=0.0001, peak_lr=0.001, warmup_steps=0),
    ],
)
def test_invalid_configuration_raises_value_error(factory):
    with pytest.raises(ValueError):
        factory()


@pytest.mark.parametrize(
    "schedule",
    [
        StepDecay(),
        ExponentialDecay(),
        CosineDecay(),
        LinearWarmup(),
    ],
)
def test_negative_step_raises_value_error(schedule):
    with pytest.raises(ValueError):
        schedule.get_lr(-1)