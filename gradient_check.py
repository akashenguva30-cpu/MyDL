import numpy as np


def check_gradient(model, loss_fn, X, y, epsilon=1e-5):

    # Analytical gradients
    y_pred = model.forward(X)
    loss = loss_fn.forward(y_pred, y)

    grad = loss_fn.backward()
    model.backward(grad)

    max_difference = 0.0

    for layer in model.layers:

        if not hasattr(layer, "W"):
            continue

        # Check weights
        for i in range(layer.W.shape[0]):
            for j in range(layer.W.shape[1]):

                original = layer.W[i, j]

                layer.W[i, j] = original + epsilon
                loss_plus = loss_fn.forward(
                    model.forward(X), y
                )

                layer.W[i, j] = original - epsilon
                loss_minus = loss_fn.forward(
                    model.forward(X), y
                )

                layer.W[i, j] = original

                numerical = (
                    loss_plus - loss_minus
                ) / (2 * epsilon)

                analytical = layer.dW[i, j]

                difference = abs(
                    analytical - numerical
                )


                if max_difference < difference:
                    max_difference = difference
                
                    print(
                                    "Largest error:",
                                    difference,
                                    "parameter:",
                                    "W",
                                    "shape:",
                                    layer.W.shape,
                                    "index:",
                                    (i, j),
                                    "analytical:",
                                    analytical,
                                    "numerical:",
                                    numerical
                                )

        # Check biases
        for j in range(layer.b.shape[0]):

            original = layer.b[j]

            layer.b[j] = original + epsilon
            loss_plus = loss_fn.forward(
                model.forward(X), y
            )

            layer.b[j] = original - epsilon
            loss_minus = loss_fn.forward(
                model.forward(X), y
            )

            layer.b[j] = original

            numerical = (
                loss_plus - loss_minus
            ) / (2 * epsilon)

            analytical = layer.db[j]

            difference = abs(
                analytical - numerical
            )

            if difference > max_difference:
                max_difference = difference

                print(
                    "Largest error:",
                    difference,
                    "parameter:",
                    "b",
                    "index:",
                    j,
                    "analytical:",
                    analytical,
                    "numerical:",
                    numerical
                )
                

    print("Maximum gradient difference:", max_difference)