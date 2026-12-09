"""Dense IDPFold2-style adaptive normalization, gated attention, and SwiGLU."""

import math

import torch
from torch import nn
from torch.nn import functional as F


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
    def __init__(self, dimension, heads):
        super().__init__()
        self.heads, self.head_dimension = heads, dimension // heads
        self.qkv = nn.Linear(dimension, dimension * 3)
        self.q_norm, self.k_norm = nn.LayerNorm(dimension), nn.LayerNorm(dimension)
        self.gate = nn.Linear(dimension, dimension)
        self.output = nn.Linear(dimension, dimension)

    def forward(self, tokens, bias, mask):
        b, n, d = tokens.shape
        q, k, v = self.qkv(tokens).chunk(3, -1)
        q, k = self.q_norm(q), self.k_norm(k)
        q, k, v = [x.reshape(b, n, self.heads, self.head_dimension).transpose(1, 2) for x in (q, k, v)]
        # Explicit attention supports exact forward-mode JVP on CPU and CUDA. No
        # flash-attention custom derivative or higher-order gradient graph is needed.
        logits = q @ k.transpose(-1, -2) / math.sqrt(self.head_dimension) + bias
        logits = logits.masked_fill(~mask[:, None, None, :], -torch.finfo(logits.dtype).max)
        attention = logits.float().softmax(-1).to(v.dtype)
        update = (attention @ v).transpose(1, 2).reshape(b, n, d)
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
    def __init__(self, dimension, condition_dimension, heads, expansion):
        super().__init__()
        self.attention_norm = AdaptiveLayerNorm(dimension, condition_dimension)
        self.attention = GatedAttention(dimension, heads)
        self.attention_gate = AdaptiveGate(dimension, condition_dimension)
        self.transition_norm = AdaptiveLayerNorm(dimension, condition_dimension)
        self.transition = SwiGLU(dimension, expansion)
        self.transition_gate = AdaptiveGate(dimension, condition_dimension)

    def forward(self, tokens, condition, bias, mask):
        update = self.attention(self.attention_norm(tokens, condition), bias, mask)
        tokens = tokens + self.attention_gate(update, condition)
        tokens = tokens + self.transition_gate(self.transition(self.transition_norm(tokens, condition)), condition)
        return tokens * mask[..., None]
