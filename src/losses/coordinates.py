"""Per-complex coordinate reductions; MSE normalization is exactly 3*N."""


def masked_mse(prediction, target, mask):
    error = ((prediction.float() - target.float()).square() * mask[..., None]).sum((-1, -2))
    return error / (3 * mask.sum(-1)).clamp_min(1)


def weighted_mean(values, weights=None):
    if weights is None:
        return values.mean()
    weights = weights.to(values)
    return (values * weights).sum() / weights.sum().clamp_min(1e-8)
