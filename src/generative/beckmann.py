"""Unguided, sequence-conditional Beckmann maps adapted from Scalable-Beckmann-Maps.

At a FIXED anchor omega, T(x; sequence, omega) is independent of interpolation t.
I_t=(1-t)z+t*x; transport target=sg(T(I_t)+J_T(I_t)(x-z)).
Endpoint: regress T(I_s; omega) to x, where s is uniform on [omega,1].
One-step inference evaluates T(z; sequence, read_anchor).
"""

import torch

from src.generative.common import adaptive_loss, center, gaussian_like
from src.model.attention import exact_attention


class BeckmannMap:
    def __init__(self, noise_scale=1.0, anchor_min=0.8, read_anchor=0.9,
                 time_mean=0.0, time_std=1.0, transport_weight=1.0, endpoint_weight=1.0,
                 adaptive_power=0.5, adaptive_epsilon=1e-3):
        if not 0 <= anchor_min <= read_anchor <= 1:
            raise ValueError("Require 0 <= anchor_min <= read_anchor <= 1")
        if noise_scale <= 0 or time_std <= 0 or adaptive_epsilon <= 0 or adaptive_power < 0:
            raise ValueError("Invalid Beckmann parameters")
        if transport_weight <= 0 or endpoint_weight <= 0:
            raise ValueError("Both Beckmann losses must have positive weights")
        self.noise_scale, self.anchor_min, self.read_anchor = noise_scale, anchor_min, read_anchor
        self.time_mean, self.time_std = time_mean, time_std
        self.transport_weight, self.endpoint_weight = transport_weight, endpoint_weight
        self.adaptive_power, self.adaptive_epsilon = adaptive_power, adaptive_epsilon

    def loss(self, model, batch):
        # JVP targets and their matching predictions must use the same arithmetic.
        with exact_attention():
            return self._loss(model, batch)

    def _loss(self, model, batch):
        clean, mask = batch["coords"], batch["mask"]
        noise = gaussian_like(clean, mask, self.noise_scale)
        time = (torch.randn(len(clean), device=clean.device) * self.time_std + self.time_mean).sigmoid()
        anchor = self.anchor_min + (1 - self.anchor_min) * torch.rand_like(time)
        endpoint_time = anchor + (1 - anchor) * torch.rand_like(time)
        xt = (1 - time[:, None, None]) * noise + time[:, None, None] * clean
        endpoint_input = (1 - endpoint_time[:, None, None]) * noise + endpoint_time[:, None, None] * clean
        core = model.module if hasattr(model, "module") else model
        # Targets need forward AD only. Detaching the JVP avoids second derivatives.
        # The ordinary wrapped forward below keeps DDP gradient synchronization intact.
        with torch.no_grad():
            value, tangent = torch.func.jvp(lambda coords: core(batch, coords, anchor),
                                            (xt,), (clean - noise,))
            target = (value + tangent).detach()
        # One wrapped forward for both terms, including in distributed training.
        paired = {key: torch.cat([value, value], 0) for key, value in batch.items()
                  if isinstance(value, torch.Tensor)}
        prediction = model(paired, torch.cat([xt, endpoint_input], 0), torch.cat([anchor, anchor], 0))
        transport_prediction, endpoint_prediction = prediction.chunk(2, 0)
        transport = adaptive_loss(transport_prediction, target, mask, self.adaptive_power, self.adaptive_epsilon,
                                  batch.get('structure_weight'))
        endpoint = adaptive_loss(endpoint_prediction, clean, mask, self.adaptive_power, self.adaptive_epsilon,
                                 batch.get('structure_weight'))
        loss = self.transport_weight * transport + self.endpoint_weight * endpoint
        return loss, {"transport": transport.detach(), "endpoint": endpoint.detach()}

    @torch.no_grad()
    def sample(self, model, features, steps=1, generator=None):
        if steps != 1:
            raise ValueError("A Beckmann map uses exactly one network evaluation; set inference steps=1")
        mask = features["mask"]
        prototype = torch.zeros((*mask.shape, 3), device=mask.device)
        noise = gaussian_like(prototype, mask, self.noise_scale, generator)
        anchor = torch.full((len(mask),), self.read_anchor, device=mask.device)
        return center(model(features, noise, anchor), mask)
