
def trainable_parameters(layer):
    """Return initialized trainable parameters and their gradients."""
    params = {}

    if hasattr(layer, "W") and hasattr(layer, "b"):
        if layer.W is not None and layer.b is not None:
            params["W"] = (layer.W, layer.dW)
            params["b"] = (layer.b, layer.db)

    if hasattr(layer, "gamma") and layer.gamma is not None:
        params["gamma"] = (layer.gamma, layer.dgamma)

    if hasattr(layer, "beta") and layer.beta is not None:
        params["beta"] = (layer.beta, layer.dbeta)

    return params
