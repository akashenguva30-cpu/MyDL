import math


class EarlyStopping:
    def __init__(self, patience=10, min_delta=0.0):
        if not isinstance(patience, int) or isinstance(patience, bool) or patience <= 0:
            raise ValueError("patience must be a positive integer.")
        if not math.isfinite(min_delta) or min_delta < 0:
            raise ValueError("min_delta must be finite and non-negative.")

        self.patience = patience
        self.min_delta = min_delta

        self.best_loss = math.inf
        self.best_epoch = None
        self.wait = 0
        self.should_stop = False
        self.is_best = False

    def step(self, validation_loss, epoch):
        if not math.isfinite(validation_loss):
            raise ValueError("validation_loss must be finite.")
        if not isinstance(epoch, int) or isinstance(epoch, bool) or epoch < 0:
            raise ValueError("epoch must be a non-negative integer.")
        if self.should_stop:
            return True

        self.is_best = (
            validation_loss < self.best_loss - self.min_delta
        )

        if self.is_best:
            self.best_loss = validation_loss
            self.best_epoch = epoch
            self.wait = 0
        else:
            self.wait += 1

        self.should_stop = self.wait >= self.patience
        return self.should_stop