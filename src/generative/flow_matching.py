"""IDPFold2's linear R3 flow: x_t = (1-t) z + t x, noise at 0, data at 1."""

import torch

from src.losses.structure import StructureLoss

from src.generative.common import cache_sequence, center, gaussian_like


class FlowMatching:
    def __init__(self, prediction="velocity", noise_scale_angstrom=10.0, time_distribution="mix_beta",
                 beta_alpha=1.9, beta_beta=1.0, time_epsilon=1e-4, loss_config=None):
        if prediction not in {"velocity", "coordinates"}:
            raise ValueError("FM prediction must be velocity or coordinates")
        if time_distribution not in {"uniform", "mix_beta"}:
            raise ValueError("Unknown FM time distribution")
        if noise_scale_angstrom <= 0 or not 0 < time_epsilon < 0.5 or min(beta_alpha, beta_beta) <= 0:
            raise ValueError("Invalid flow matching parameters")
        self.prediction, self.noise_scale_angstrom = prediction, noise_scale_angstrom
        self.time_distribution, self.time_epsilon = time_distribution, time_epsilon
        self.beta_alpha, self.beta_beta = beta_alpha, beta_beta
        self.structure_loss = StructureLoss(**dict(loss_config or {}))

    def loss(self, model, batch):
        clean, mask = batch["coords"], batch["mask"]
        noise = gaussian_like(clean, mask, self.noise_scale_angstrom)
        time = torch.rand(len(clean), device=clean.device)
        if self.time_distribution == "mix_beta":
            beta = torch.distributions.Beta(self.beta_alpha, self.beta_beta).sample(time.shape).to(clean.device)
            time = torch.where(torch.rand_like(time) < 0.02, time, beta)
        time = time.clamp(self.time_epsilon, 1 - self.time_epsilon)
        xt = (1 - time[:, None, None]) * noise + time[:, None, None] * clean
        prediction = model(batch, xt, time)
        return self.structure_loss.flow_matching(prediction, self.prediction, xt, noise, clean, time, mask,
                                                 batch.get('structure_weight'), batch=batch)

    @torch.no_grad()
    def sample(self, model, features, steps=100, generator=None):
        if steps < 1:
            raise ValueError("FM sampling steps must be positive")
        features = cache_sequence(model, features)
        mask = features["mask"]
        shape = (*mask.shape, 3)
        prototype = torch.zeros(shape, device=mask.device)
        coords = gaussian_like(prototype, mask, self.noise_scale_angstrom, generator)
        for step in range(steps):
            time = torch.full((len(mask),), step / steps, device=mask.device)
            output = model(features, coords, time)
            velocity = output if self.prediction == "velocity" else (output - coords) / (1 - time[:, None, None])
            coords = center(coords + velocity / steps, mask)
        return coords
