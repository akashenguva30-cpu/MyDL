
class Sequential:
    def __init__(self, layers):
        self.layers = layers

    def forward(self, X):
        for layer in self.layers:
            X = layer.forward(X)
        return X

    def backward(self, grad):
        for layer in reversed(self.layers):
            grad = layer.backward(grad)
        return grad

    def fit(
        self,
        X,
        y,
        loss_fn,
        optimizer,
        epochs=1000,
        verbose=True,
        regularization=None,
    ):
        # Enable training mode for layers that support it.
        for layer in self.layers:
            if hasattr(layer, "training"):
                layer.training = True

        for epoch in range(epochs):
            # Forward pass
            y_pred = self.forward(X)

            # Calculate data loss and regularization penalty
            loss = loss_fn.forward(y_pred, y)

            penalty = (
                regularization.penalty(self)
                if regularization is not None
                else 0.0
            )

            total_loss = loss + penalty

            # Backpropagation
            grad = loss_fn.backward()
            self.backward(grad)

            # Update weights
            if regularization is None:
                optimizer.step(self)
            else:
                optimizer.step(self, regularization=regularization)

            # Logging
            if verbose and epoch % 1000 == 0:
                print(
                    f"Epoch {epoch}, "
                    f"Data Loss: {loss:.6f}, "
                    f"Penalty: {penalty:.6f}, "
                    f"Total Loss: {total_loss:.6f}"
                )

        # Disable Dropout for inference after training.
        for layer in self.layers:
            if hasattr(layer, "training"):
                layer.training = False

    def predict(self, X):
        # Ensure Dropout is disabled during prediction.
        for layer in self.layers:
            if hasattr(layer, "training"):
                layer.training = False

        return self.forward(X)
