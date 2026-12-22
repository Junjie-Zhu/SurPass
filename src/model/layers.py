"""Adaptive normalization, gated attention with selectable kernels, and SwiGLU."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from src.model.attention import attention, explicit_attention, resolve_backend, validate_backend


def sinusoidal_embedding(value, dimension):
    half = dimension // 2
    frequencies = torch.exp(-math.log(10000) * torch.arange(half, device=value.device) / max(half - 1, 1))
    phase = value.float()[..., None] * frequencies
    return F.pad(torch.cat([phase.sin(), phase.cos()], -1), (0, dimension - 2 * half))


class AdaptiveLayerNorm(nn.Module):
    def __init__(self, dimension, condition_dimension):
        super().__init__()
        self.norm = nn.LayerNorm(dimension, elementwise_affine=False)
        self.condition_norm = nn.LayerNorm(condition_dimension)
        self.scale = nn.Linear(condition_dimension, dimension)
        self.shift = nn.Linear(condition_dimension, dimension, bias=False)

    def forward(self, tokens, condition):
        condition = self.condition_norm(condition)
        return self.norm(tokens) * self.scale(condition).sigmoid() + self.shift(condition)


class AdaptiveGate(nn.Module):
    def __init__(self, dimension, condition_dimension):
        super().__init__()
        self.projection = nn.Linear(condition_dimension, dimension)
        nn.init.zeros_(self.projection.weight)
        nn.init.constant_(self.projection.bias, -2.)

    def forward(self, update, condition):
        return update * self.projection(condition).sigmoid()


class GatedAttention(nn.Module):
    def __init__(self, dimension, heads, attention_backend='auto'):
        super().__init__()
        self.heads, self.head_dimension = heads, dimension // heads
        self.attention_backend = validate_backend(attention_backend)
        self.qkv = nn.Linear(dimension, dimension * 3)
        self.q_norm, self.k_norm = nn.LayerNorm(dimension), nn.LayerNorm(dimension)
        self.gate = nn.Linear(dimension, dimension)
        self.output = nn.Linear(dimension, dimension)

    def forward(self, tokens, bias, mask, cross_chain=None):
        b, n, d = tokens.shape
        q, k, v = self.qkv(tokens).chunk(3, -1)
        q, k = self.q_norm(q), self.k_norm(k)
        q, k, v = [x.reshape(b, n, self.heads, self.head_dimension).transpose(1, 2) for x in (q, k, v)]
        selection = mask[:, None, :].expand(-1, n, -1)
        update = attention(q, k, v, bias, selection, self.attention_backend).transpose(1, 2).reshape(b, n, d)
        return self.output(update * self.gate(tokens).sigmoid()) * mask[..., None]


class ChainGatedAttention(GatedAttention):
    """Independent intra/inter-chain attention with an inspectable per-head mixture.

    A missing branch contributes zero. Registers belong to the intra branch;
    neither chain IDs nor their ordering are embedded as absolute numbers.
    """

    def __init__(self, dimension, heads, attention_backend='auto'):
        super().__init__(dimension, heads, attention_backend)
        self.chain_gate = nn.Linear(dimension, heads)

    def forward(self, tokens, bias, mask, cross_chain=None):
        if cross_chain is None:
            return super().forward(tokens, bias, mask)
        b, n, d = tokens.shape
        q, k, v = self.qkv(tokens).chunk(3, -1)
        q, k = self.q_norm(q), self.k_norm(k)
        q, k, v = [x.reshape(b, n, self.heads, self.head_dimension).transpose(1, 2) for x in (q, k, v)]
        valid = mask[:, :, None] & mask[:, None, :]
        selected_backend = resolve_backend(self.attention_backend, q)
        # Share QK across branches on the explicit/BM path, as in the original code.
        logits = (q @ k.transpose(-1, -2) / math.sqrt(self.head_dimension) + bias) if selected_backend == 'explicit' else None

        def branch(selection):
            selection = selection & valid
            if selected_backend == 'explicit':
                return explicit_attention(q, k, v, bias, selection, logits)
            # Preserve 'auto' so an eligible Flex kernel can fall back to SDPA
            # when its compiled tile exceeds this device's resources.
            return attention(q, k, v, bias, selection, self.attention_backend)

        gate = self.chain_gate(tokens).sigmoid().transpose(1, 2)[..., None]
        # If no inter-chain keys exist, keep the full intra-chain signal.
        gate = gate * (cross_chain & valid).any(-1)[:, None, :, None]
        update = (1 - gate) * branch(~cross_chain) + gate * branch(cross_chain)
        update = update.transpose(1, 2).reshape(b, n, d)
        return self.output(update * self.gate(tokens).sigmoid()) * mask[..., None]


class SwiGLU(nn.Module):
    def __init__(self, dimension, expansion=2):
        super().__init__()
        self.input = nn.Linear(dimension, 2 * dimension * expansion, bias=False)
        self.output = nn.Linear(dimension * expansion, dimension, bias=False)

    def forward(self, tokens):
        values, gates = self.input(tokens).chunk(2, -1)
        return self.output(values * F.silu(gates))


class TransformerBlock(nn.Module):
    def __init__(self, dimension, condition_dimension, heads, expansion, chain_gated=False, attention_backend='auto'):
        super().__init__()
        self.attention_norm = AdaptiveLayerNorm(dimension, condition_dimension)
        self.attention = (ChainGatedAttention if chain_gated else GatedAttention)(dimension, heads, attention_backend)
        self.attention_gate = AdaptiveGate(dimension, condition_dimension)
        self.transition_norm = AdaptiveLayerNorm(dimension, condition_dimension)
        self.transition = SwiGLU(dimension, expansion)
        self.transition_gate = AdaptiveGate(dimension, condition_dimension)

    def forward(self, tokens, condition, bias, mask, cross_chain=None):
        update = self.attention(self.attention_norm(tokens, condition), bias, mask, cross_chain)
        tokens = tokens + self.attention_gate(update, condition)
        tokens = tokens + self.transition_gate(self.transition(self.transition_norm(tokens, condition)), condition)
        return tokens * mask[..., None]
