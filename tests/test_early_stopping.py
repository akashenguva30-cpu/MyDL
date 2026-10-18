import pytest

from training.early_stopping import EarlyStopping


def test_first_epoch_becomes_best():
    stopper = EarlyStopping(patience=3)

    assert stopper.step(0.5, 0) is False
    assert stopper.best_loss == 0.5
    assert stopper.best_epoch == 0
    assert stopper.is_best is True


def test_improvement_resets_patience():
    stopper = EarlyStopping(patience=3)

    stopper.step(0.5, 0)
    stopper.step(0.6, 1)
    stopper.step(0.55, 2)

    assert stopper.wait == 2

    stopper.step(0.4, 3)

    assert stopper.wait == 0
    assert stopper.best_loss == 0.4
    assert stopper.best_epoch == 3
    assert stopper.is_best is True


def test_stops_after_patience_is_exhausted():
    stopper = EarlyStopping(patience=3)

    assert stopper.step(0.5, 0) is False
    assert stopper.step(0.6, 1) is False
    assert stopper.step(0.7, 2) is False
    assert stopper.step(0.8, 3) is True

    assert stopper.best_epoch == 0


def test_min_delta_controls_qualifying_improvement():
    stopper = EarlyStopping(patience=3, min_delta=0.01)

    stopper.step(0.5, 0)
    stopper.step(0.495, 1)

    assert stopper.is_best is False
    assert stopper.best_loss == 0.5
    assert stopper.wait == 1


def test_invalid_arguments_raise_value_error():
    with pytest.raises(ValueError):
        EarlyStopping(patience=0)

    with pytest.raises(ValueError):
        EarlyStopping(min_delta=-0.1)


def test_non_finite_validation_loss_is_rejected():
    stopper = EarlyStopping()

    with pytest.raises(ValueError):
        stopper.step(float("nan"), 0)