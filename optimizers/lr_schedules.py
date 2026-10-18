import math


class StepDecay:
    """Reduce the learning rate by a fixed factor at regular intervals."""

    def __init__(self, initial_lr=0.1, gamma=0.5, step_size=100):
        if initial_lr <= 0:
            raise ValueError("initial_lr must be positive.")
        if not 0 < gamma < 1:
            raise ValueError("gamma must be between 0 and 1.")
        if not isinstance(step_size, int) or isinstance(step_size, bool) or step_size <= 0:
            raise ValueError("step_size must be a positive integer.")

        self.initial_lr = initial_lr
        self.gamma = gamma
        self.step_size = step_size

    def get_lr(self, step):
        if step < 0:
            raise ValueError("step must be non-negative.")

        return self.initial_lr * self.gamma ** (step // self.step_size)


class ExponentialDecay:
    """Reduce the learning rate exponentially at every step."""

    def __init__(self, initial_lr=0.1, gamma=0.99):
        if initial_lr <= 0:
            raise ValueError("initial_lr must be positive.")
        if not 0 < gamma < 1:
            raise ValueError("gamma must be between 0 and 1.")

        self.initial_lr = initial_lr
        self.gamma = gamma

    def get_lr(self, step):
        if step < 0:
            raise ValueError("step must be non-negative.")

        return self.initial_lr * self.gamma ** step


class CosineDecay:
    """Smoothly decay the learning rate from initial_lr to min_lr."""

    def __init__(self, initial_lr=0.1, min_lr=0.001, total_steps=1000):
        if initial_lr <= 0:
            raise ValueError("initial_lr must be positive.")
        if min_lr < 0 or min_lr > initial_lr:
            raise ValueError("min_lr must be between 0 and initial_lr.")
        if not isinstance(total_steps, int) or isinstance(total_steps, bool) or total_steps <= 0:
            raise ValueError("total_steps must be a positive integer.")

        self.initial_lr = initial_lr
        self.min_lr = min_lr
        self.total_steps = total_steps

    def get_lr(self, step):
        if step < 0:
            raise ValueError("step must be non-negative.")

        progress = min(step, self.total_steps) / self.total_steps
        cosine = (1 + math.cos(math.pi * progress)) / 2

        return self.min_lr + (self.initial_lr - self.min_lr) * cosine


class LinearWarmup:
    """Increase the learning rate linearly from start_lr to peak_lr."""

    def __init__(self, start_lr=0.0001, peak_lr=0.001, warmup_steps=1000):
        if start_lr < 0:
            raise ValueError("start_lr must be non-negative.")
        if peak_lr <= 0 or peak_lr < start_lr:
            raise ValueError("peak_lr must be positive and >= start_lr.")
        if not isinstance(warmup_steps, int) or isinstance(warmup_steps, bool) or warmup_steps <= 0:
            raise ValueError("warmup_steps must be a positive integer.")

        self.start_lr = start_lr
        self.peak_lr = peak_lr
        self.warmup_steps = warmup_steps

    def get_lr(self, step):
        if step < 0:
            raise ValueError("step must be non-negative.")

        progress = min(step / self.warmup_steps, 1.0)

        return self.start_lr + progress * (self.peak_lr - self.start_lr)