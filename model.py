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

    def fit(self, X, y, loss_fn, optimizer, epochs=1000, verbose=True):

        for epoch in range(epochs):

            # Forward
            y_pred = self.forward(X)

            # Loss
            loss = loss_fn.forward(y_pred, y)

            # Backward
            grad = loss_fn.backward()
            self.backward(grad)

            # Update parameters
            optimizer.step(self)

            if verbose and epoch % 1000 == 0:
                print(f"Epoch {epoch}, Loss: {loss}")