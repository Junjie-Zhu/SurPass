"""One residue stream conditioned on sequence, noisy Cα coordinates, and time/anchor.

The pair features produce static attention biases per evaluation; there is no
evolving pair representation, triangle stack, cross-chain tower, or MoE.
"""

import torch
from torch import nn
from torch.nn import functional as F

from src.model.layers import SwiGLU, TransformerBlock, sinusoidal_embedding


class AttentionBias(nn.Module):
    def __init__(self, heads, relative_position=32, distance_bins=32, distance_max=3.0):
        super().__init__()
        if relative_position < 1 or distance_bins < 2 or distance_max <= 0:
            raise ValueError("Invalid attention bias dimensions")
        self.relative_position = relative_position
        self.relative = nn.Embedding(2 * relative_position + 2, heads)
        self.distance = nn.Linear(distance_bins, heads, bias=False)
        self.register_buffer("centers", torch.linspace(0, distance_max, distance_bins))
        self.width = distance_max / (distance_bins - 1)

    def forward(self, features, noisy_coords):
        chain, index = features["chain_index"], features["residue_index"]
        same_chain = chain[:, :, None] == chain[:, None, :]
        relative = (index[:, :, None] - index[:, None, :]).clamp(-self.relative_position, self.relative_position)
        relative = torch.where(same_chain, relative + self.relative_position, 2 * self.relative_position + 1)
        # Smooth squared distances instead of hard bins: the Beckmann JVP must
        # include the coordinate dependence of the attention bias (including self pairs).
        squared_distance = (noisy_coords[:, :, None] - noisy_coords[:, None, :]).square().sum(-1)
        distance = (squared_distance + 1e-8).sqrt()
        radial = torch.exp(-0.5 * ((distance[..., None] - self.centers) / self.width).square())
        return (self.relative(relative) + self.distance(radial)).permute(0, 3, 1, 2)


class SurPass(nn.Module):
    def __init__(self, token_dim=768, num_layers=10, num_heads=12, condition_dim=512,
                 time_dim=256, index_dim=128, plm_dim=1280, expansion=2,
                 num_registers=10, relative_position=32, distance_bins=32, distance_max=3.0):
        super().__init__()
        if token_dim < 1 or num_heads < 1 or token_dim % num_heads or num_layers < 1:
            raise ValueError("Positive num_heads must divide token_dim; num_layers must be positive")
        if min(time_dim, index_dim, condition_dim) < 2 or plm_dim < 0 or num_registers < 0:
            raise ValueError("Invalid feature dimensions")
        self.token_dim, self.time_dim, self.index_dim, self.plm_dim = token_dim, time_dim, index_dim, plm_dim
        self.aatype = nn.Embedding(21, token_dim)
        self.index = nn.Linear(index_dim, token_dim, bias=False)
        self.chain_break = nn.Embedding(2, token_dim)
        self.plm = nn.Linear(plm_dim, token_dim, bias=False) if plm_dim else None
        self.coordinate_input = nn.Linear(3, token_dim, bias=False)
        self.time = nn.Sequential(nn.Linear(time_dim, condition_dim), nn.SiLU(), nn.Linear(condition_dim, condition_dim))
        self.condition_transition = nn.Sequential(SwiGLU(condition_dim), SwiGLU(condition_dim))
        self.bias = AttentionBias(num_heads, relative_position, distance_bins, distance_max)
        self.registers = nn.Parameter(torch.randn(num_registers, token_dim) / 20) if num_registers else None
        self.blocks = nn.ModuleList([TransformerBlock(token_dim, condition_dim, num_heads, expansion)
                                     for _ in range(num_layers)])
        self.output_norm = nn.LayerNorm(token_dim)
        self.output = nn.Linear(token_dim, 3, bias=False)

    def forward(self, features, noisy_coords, time):
        """Return [B,N,3]: FM velocity/clean coordinates or Beckmann endpoint.

        `time` is interpolation t for flow matching, and anchor omega for a
        Beckmann map. The Beckmann map never receives interpolation time t.
        """
        mask = features["mask"]
        noisy_coords = noisy_coords * mask[..., None]
        tokens = (self.aatype(features["aatype"])
                  + self.index(sinusoidal_embedding(features["residue_index"], self.index_dim))
                  + self.chain_break(features["chain_break"].long())
                  + self.coordinate_input(noisy_coords))
        if self.plm is not None:
            if "plm_embedding" not in features or features["plm_embedding"].shape[-1] != self.plm_dim:
                raise ValueError(f"Expected per-residue PLM embeddings of dimension {self.plm_dim}")
            tokens = tokens + self.plm(features["plm_embedding"])
        tokens = tokens * mask[..., None]
        condition = self.time(sinusoidal_embedding(time * 1000, self.time_dim))[:, None]
        condition = self.condition_transition(condition)
        bias = self.bias(features, noisy_coords)
        registers = 0 if self.registers is None else len(self.registers)
        if registers:
            tokens = torch.cat([self.registers[None].expand(len(tokens), -1, -1), tokens], 1)
            mask = F.pad(mask, (registers, 0), value=True)
            bias = F.pad(bias, (registers, 0, registers, 0))
        for block in self.blocks:
            tokens = block(tokens, condition, bias, mask)
        prediction = self.output(self.output_norm(tokens[:, registers:]))
        mask = features["mask"]
        prediction = prediction * mask[..., None]
        # Whole-system centering preserves relative placement between chains.
        mean = prediction.sum(1, keepdim=True) / mask.sum(1, keepdim=True).clamp_min(1)[..., None]
        return (prediction - mean) * mask[..., None]
