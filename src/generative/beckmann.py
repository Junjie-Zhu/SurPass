"""Unguided, sequence-conditional Beckmann maps adapted from Scalable-Beckmann-Maps.

At a FIXED boundary level gamma, T(x; sequence, gamma) is independent of interpolation t.
I_t=(1-t)z+t*x; transport target=sg(T(I_t)+J_T(I_t)(x-z)).
Algorithm 2: equal logit-normal/late-uniform transport times; half-diagonal boundary.
One-step inference evaluates T(z; sequence, read_anchor).
Optional output-JVP rigid-motion removal changes the stopped target only.
"""

import torch

from src.generative.common import cache_sequence, center, gaussian_like
from src.model.attention import exact_attention
from src.losses.structure import StructureLoss
from src.losses.coordinates import masked_mse, weighted_mean
from src.losses.geometry import split_rigid_motion


class BeckmannMap:
    def __init__(self, noise_scale_angstrom=10.0, anchor_min=0.8, read_anchor=0.9,
                 time_mean=-1.2, time_std=1.0, late_time_min=0.3,
                 late_time_probability=0.5, boundary_diagonal_probability=0.5,
                 remove_transport_rigid_motion=False, loss_config=None):
        if not 0 <= anchor_min <= read_anchor <= 1:
            raise ValueError("Require 0 <= anchor_min <= read_anchor <= 1")
        if noise_scale_angstrom <= 0 or time_std <= 0:
            raise ValueError("Invalid Beckmann parameters")
        if not 0 <= late_time_min <= anchor_min:
            raise ValueError('Require 0 <= late_time_min <= anchor_min')
        if not 0 <= late_time_probability <= 1 or not 0 <= boundary_diagonal_probability <= 1:
            raise ValueError('Time mixture probabilities must lie in [0,1]')
        self.noise_scale_angstrom, self.anchor_min, self.read_anchor = noise_scale_angstrom, anchor_min, read_anchor
        self.time_mean, self.time_std = time_mean, time_std
        self.late_time_min, self.late_time_probability = late_time_min, late_time_probability
        self.boundary_diagonal_probability = boundary_diagonal_probability
        self.remove_transport_rigid_motion = remove_transport_rigid_motion
        self.structure_loss = StructureLoss(**dict(loss_config or {}))

    def sample_times(self, count, device):
        """SBM Algorithm 2, p.29: return transport S, boundary level γ, boundary S′.

        Only γ is a network input. S and S′ choose the two noisy inputs.
        """
        anchor = self.anchor_min + (1 - self.anchor_min) * torch.rand(count, device=device)
        early = (torch.randn(count, device=device) * self.time_std + self.time_mean).sigmoid()
        late = self.late_time_min + (anchor - self.late_time_min) * torch.rand_like(anchor)
        time = torch.where(torch.rand_like(anchor) < self.late_time_probability, late, early)
        boundary = anchor + (1 - anchor) * torch.rand_like(anchor)
        boundary = torch.where(torch.rand_like(anchor) < self.boundary_diagonal_probability, anchor, boundary)
        return time, anchor, boundary

    def loss(self, model, batch):
        # JVP targets and their matching predictions must use the same arithmetic.
        with exact_attention():
            return self._loss(model, batch)

    def _loss(self, model, batch):
        clean, mask = batch["coords"], batch["mask"]
        noise = gaussian_like(clean, mask, self.noise_scale_angstrom)
        time, anchor, endpoint_time = self.sample_times(len(clean), clean.device)
        xt = (1 - time[:, None, None]) * noise + time[:, None, None] * clean
        endpoint_input = (1 - endpoint_time[:, None, None]) * noise + endpoint_time[:, None, None] * clean
        core = model.module if hasattr(model, "module") else model
        # Targets need forward AD only. Detaching the JVP avoids second derivatives.
        # The ordinary wrapped forward below keeps DDP gradient synchronization intact.
        with torch.no_grad():
            value, tangent = torch.func.jvp(lambda coords: core(batch, coords, anchor),
                                            (xt,), (clean - noise,))
            projection_terms = {}
            if self.remove_transport_rigid_motion:
                rigid, shape = split_rigid_motion(value, tangent, mask)
                weights = batch.get('structure_weight')
                zero = torch.zeros_like(tangent)
                projection_terms = {
                    'bm_transport_unprojected_mse': weighted_mean(masked_mse(tangent, zero, mask), weights),
                    'bm_transport_removed_rigid_mse': weighted_mean(masked_mse(rigid, zero, mask), weights)}
                tangent = shape
            target = (value + tangent).detach()
        # One wrapped forward for both terms, including in distributed training.
        paired = {key: torch.cat([value, value], 0) for key, value in batch.items()
                  if isinstance(value, torch.Tensor)}
        # Capture final-layer activations only for optional analytic gradient balancing.
        # No extra backward through the network, second derivatives or persistent state.
        head_features, hook = [], None
        if self.structure_loss.bm_balance_gradients:
            if not isinstance(getattr(core, 'output', None), torch.nn.Linear) or core.output.bias is not None:
                raise ValueError('BM gradient balancing requires a bias-free linear coordinate output head')
            hook = core.output.register_forward_pre_hook(lambda module, inputs: head_features.append(inputs[0].detach()))
        try:
            prediction = model(paired, torch.cat([xt, endpoint_input], 0), torch.cat([anchor, anchor], 0))
        finally:
            if hook is not None:
                hook.remove()
        transport_prediction, endpoint_prediction = prediction.chunk(2, 0)
        loss, terms = self.structure_loss.beckmann(
            transport_prediction, target, endpoint_prediction, clean, mask, batch.get('structure_weight'),
            head_features=head_features[0] if head_features else None,
            output_scale=core.coordinate_scale_angstrom if head_features else 1.,
            batch=batch, synchronize_balance=core.training and torch.is_grad_enabled())
        return loss, {**terms, **projection_terms}

    @torch.no_grad()
    def sample(self, model, features, steps=1, generator=None):
        if type(steps) is not int or steps < 1:
            raise ValueError("Beckmann steps must be a positive integer")
        if steps > 1:
            features = cache_sequence(model, features)
        mask = features["mask"]
        prototype = torch.zeros((*mask.shape, 3), device=mask.device)
        noise = gaussian_like(prototype, mask, self.noise_scale_angstrom, generator)
        anchor = torch.full((len(mask),), self.read_anchor, device=mask.device)
        # Experimental fixed-anchor refinement, with no additional noise.
        coords = noise
        for _ in range(steps):
            coords = center(model(features, coords, anchor), mask)
        return coords
