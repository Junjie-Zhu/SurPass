"""Sequence encoder and coordinate decoder with occasional low-rank bias updates.

All persistent latents are [B,N,D]. Pair tensors are attention biases/readouts;
there is no triangle stack, all-atom decoder, EDM preconditioning or MLX backend.
"""

import math

import torch
from torch import nn
from torch.nn import functional as F

from src.model.heads import AnnotationHeads, ContactReadout, chemical_features
from src.model.layers import SwiGLU, TransformerBlock, sinusoidal_embedding
from src.model.attention import validate_backend


class AttentionBias(nn.Module):
    def __init__(self, heads, relative_position=32, distance_bins=32, distance_max_angstrom=30.0):
        super().__init__()
        if relative_position < 1 or distance_bins < 2 or distance_max_angstrom <= 0:
            raise ValueError('Invalid attention bias dimensions')
        self.relative_position = relative_position
        self.relative = nn.Embedding(2 * relative_position + 2, heads)
        self.distance = nn.Linear(distance_bins, heads, bias=False)
        self.register_buffer('centers', torch.linspace(0, distance_max_angstrom, distance_bins))
        self.width = distance_max_angstrom / (distance_bins - 1)

    def forward(self, features, noisy_coords=None):
        chain, index = features['chain_index'], features['residue_index']
        same = chain[:, :, None] == chain[:, None, :]
        relative = (index[:, :, None] - index[:, None, :]).clamp(-self.relative_position, self.relative_position)
        relative = torch.where(same, relative + self.relative_position, 2 * self.relative_position + 1)
        bias = self.relative(relative)
        if noisy_coords is not None:
            squared = (noisy_coords[:, :, None] - noisy_coords[:, None, :]).square().sum(-1)
            distance = (squared + 1e-6).sqrt()
            radial = torch.exp(-.5 * ((distance[..., None] - self.centers) / self.width).square())
            bias = bias + self.distance(radial)
        return bias.permute(0, 3, 1, 2)


class PairBiasUpdate(nn.Module):
    """Low-rank token projection; no evolving N×N×D pair state."""
    def __init__(self, dimension, heads, rank):
        super().__init__()
        self.projection = nn.Linear(dimension, 2 * rank, bias=False)
        self.scale = nn.Parameter(torch.full((heads,), .01))

    def forward(self, tokens):
        left, right = self.projection(tokens).chunk(2, -1)
        score = left @ right.transpose(-1, -2) / math.sqrt(left.shape[-1])
        score = (score + score.transpose(-1, -2)) / 2
        return score[:, None] * self.scale[None, :, None, None]


class SurPass(nn.Module):
    def __init__(self, token_dim=640, num_layers=10, num_heads=10, condition_dim=512,
                 time_dim=256, index_dim=128, plm_dim=1280, expansion=2,
                 num_registers=10, relative_position=32, distance_bins=32, distance_max_angstrom=30.0,
                 encoder_layers=4, pair_update_every=4, pair_rank=32, chain_gated=False, attention_backend='auto',
                 coordinate_scale_angstrom=16.0):
        super().__init__()
        if token_dim < 1 or num_heads < 1 or token_dim % num_heads or min(num_layers, encoder_layers) < 1:
            raise ValueError('Positive num_heads must divide token_dim; depths must be positive')
        if min(time_dim, index_dim, condition_dim) < 2 or plm_dim < 0 or num_registers < 0:
            raise ValueError('Invalid feature dimensions')
        if pair_update_every < 1 or pair_rank < 1:
            raise ValueError('Pair update interval and rank must be positive')
        if not math.isfinite(coordinate_scale_angstrom) or coordinate_scale_angstrom <= 0:
            raise ValueError('coordinate_scale_angstrom must be finite and positive')
        self.coordinate_scale_angstrom = coordinate_scale_angstrom
        self.token_dim, self.time_dim, self.index_dim, self.plm_dim = token_dim, time_dim, index_dim, plm_dim
        self.pair_update_every = pair_update_every
        self.chain_gated = chain_gated
        self.attention_backend = validate_backend(attention_backend)

        ## single representation encoding
        # general features
        self.aatype = nn.Embedding(21, token_dim)
        self.index = nn.Linear(index_dim, token_dim, bias=False)
        self.chain_break = nn.Embedding(2, token_dim)
        # chemical features for contact prediction
        self.register_buffer('chemistry', chemical_features())
        self.chemical_projection = nn.Linear(6, token_dim, bias=False)
        # plm
        self.plm = nn.Linear(plm_dim, token_dim, bias=False) if plm_dim else None
        # noisy structure for FM or BM
        self.coordinate_input = nn.Linear(3, token_dim, bias=False)

        ## condition representation encoding
        self.encoder_condition = nn.Parameter(torch.zeros(1, 1, condition_dim))
        self.time = nn.Sequential(nn.Linear(time_dim, condition_dim), nn.SiLU(), nn.Linear(condition_dim, condition_dim))
        self.condition_transition = nn.Sequential(SwiGLU(condition_dim), SwiGLU(condition_dim))

        ## pair representation encoding
        self.bias = AttentionBias(num_heads, relative_position, distance_bins, distance_max_angstrom)

        ## register empty tokens
        self.registers = nn.Parameter(torch.randn(num_registers, token_dim) / 20) if num_registers else None

        ## main trunks and output heads
        self.encoder = nn.ModuleList([TransformerBlock(token_dim, condition_dim, num_heads, expansion, chain_gated, attention_backend)
                                      for _ in range(encoder_layers)])
        self.blocks = nn.ModuleList([TransformerBlock(token_dim, condition_dim, num_heads, expansion, chain_gated, attention_backend)
                                     for _ in range(num_layers)])
        self.fusion = nn.Linear(2 * token_dim, token_dim)
        self.pair_updates = nn.ModuleList([PairBiasUpdate(token_dim, num_heads, pair_rank)
                                          for _ in range((num_layers - 1) // pair_update_every)])
        self.contact_head = ContactReadout(token_dim, pair_rank)
        self.contact_bias_scale = nn.Parameter(torch.full((num_heads,), .01))
        self.annotation_heads = AnnotationHeads(token_dim)
        self.output_norm = nn.LayerNorm(token_dim)
        self.output = nn.Linear(token_dim, 3, bias=False)

    def encode(self, features):
        """Coordinate/time-independent sequence encoding, shared with annotation learning."""
        mask = features['mask']
        tokens = (self.aatype(features['aatype'])
                  + self.index(sinusoidal_embedding(features['residue_index'], self.index_dim))
                  + self.chain_break(features['chain_break'].long())
                  + self.chemical_projection(self.chemistry[features['aatype']]))
        if self.plm is not None:
            tokens = tokens + self.plm(features['plm_embedding'])
        cross = (features['chain_index'][:, :, None] != features['chain_index'][:, None, :]) if self.chain_gated else None
        bias = self.bias(features)
        for block in self.encoder:
            tokens = block(tokens, self.encoder_condition, bias, mask, cross)
        return tokens * mask[..., None]

    def forward(self, features, noisy_coords=None, time=None, mode='structure', candidate_coords=None):
        encoded = features.get('_sequence_encoding')
        if encoded is None:
            encoded = self.encode(features)
        if mode == 'auxiliary':
            contacts = self.contact_head(encoded, features)
            return self.annotation_heads(encoded, contacts, features, candidate_coords)
        if mode != 'structure':
            raise ValueError(f'Unknown model mode: {mode}')
        if noisy_coords is None or time is None:
            raise ValueError('Structure decoding requires noisy coordinates and time/anchor')

        # prepare featurized inputs
        mask = features['mask']
        noisy_coords = noisy_coords * mask[..., None]
        # Public coordinates/velocities use Å; learned Cartesian channels use Å/16.
        coordinate_tokens = self.coordinate_input(noisy_coords / self.coordinate_scale_angstrom)
        tokens = self.fusion(torch.cat([encoded, coordinate_tokens], -1)) * mask[..., None]  # single
        condition = self.condition_transition(self.time(sinusoidal_embedding(time * 1000, self.time_dim))[:, None])  # condition
        bias = self.bias(features, noisy_coords)  # pair

        # add predicted contact features to pair representation
        contacts = self.contact_head(encoded, features)
        bias = bias + contacts[:, None] * self.contact_bias_scale[None, :, None, None]

        # register cross attention regions and empty tokens
        cross = (features['chain_index'][:, :, None] != features['chain_index'][:, None, :]) if self.chain_gated else None
        registers = 0 if self.registers is None else len(self.registers)
        if registers:
            tokens = torch.cat([self.registers[None].expand(len(tokens), -1, -1), tokens], 1)
            mask = F.pad(mask, (registers, 0), value=True)
            bias = F.pad(bias, (registers, 0, registers, 0))
            if cross is not None:
                cross = F.pad(cross, (registers, 0, registers, 0))

        # main decoder trunks
        current_bias = bias
        for i, block in enumerate(self.blocks):
            if i and i % self.pair_update_every == 0:
                current_bias = bias + self.pair_updates[i // self.pair_update_every - 1](tokens)
            tokens = block(tokens, condition, current_bias, mask, cross)
        prediction = self.output(self.output_norm(tokens[:, registers:])) * self.coordinate_scale_angstrom
        prediction = prediction * features['mask'][..., None]
        mean = prediction.sum(1, keepdim=True) / features['mask'].sum(1, keepdim=True).clamp_min(1)[..., None]
        return (prediction - mean) * features['mask'][..., None]
