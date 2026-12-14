"""Single-stock Transformer and 35 MMoE tasks, ordered by horizon then Z window.

Day tokens must all precede the forecast interval. Attention is bidirectional
within this observed history. The embedding can be reused by an ETF model.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F


PERIODS = (5, 10, 15, 30, 60, 90, 180, 360)
MAX_TOKENS = 360 * 4
HORIZONS = 7
Z_WINDOWS = (3, 7, 14, 28)
Z_TASKS = HORIZONS * len(Z_WINDOWS)
RETURN_STEP = 0.001  # Raw decimal returns, 0.1 percentage point.


@dataclass(frozen=True)
class ModelConfig:
    input_dim: int
    d_model: int = 128
    nhead: int = 4
    num_layers: int = 3
    dropout: float = 0.1
    num_experts: int = 4
    expert_dim: int = 64
    num_components: int = 3
    tree_depth: int = 100

    def __post_init__(self):
        if min(self.input_dim, self.d_model, self.nhead, self.num_layers,
               self.num_experts, self.expert_dim, self.num_components, self.tree_depth) < 1:
            raise ValueError("All model dimensions and layer counts must be positive")
        if self.d_model % self.nhead or not 0 <= self.dropout < 1:
            raise ValueError("d_model must be divisible by nhead and dropout in [0, 1)")


class _TaskHeads(nn.Module):
    """One independent linear readout per task, vectorized over the batch."""

    def __init__(self, tasks: int, width: int, outputs: int):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(tasks, width, outputs))
        self.bias = nn.Parameter(torch.zeros(tasks, outputs))
        nn.init.uniform_(self.weight, -1 / math.sqrt(width), 1 / math.sqrt(width))

    def forward(self, x: Tensor) -> Tensor:
        return torch.einsum("bti,tio->bto", x, self.weight) + self.bias


class StockModel(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        width = config.d_model
        self.features = nn.Sequential(nn.Linear(config.input_dim, width), nn.LayerNorm(width))
        self.register_buffer("periods", torch.tensor(PERIODS, dtype=torch.float32))
        self.position = nn.Linear(2 * len(PERIODS) + 1, width, bias=False)
        self.layers = nn.ModuleList(
            nn.TransformerEncoderLayer(
                width, config.nhead, dim_feedforward=4 * width, dropout=config.dropout,
                activation="gelu", batch_first=True, norm_first=True,
            ) for _ in range(config.num_layers)
        )
        self.norm = nn.LayerNorm(width)
        self.experts = nn.ModuleList(
            nn.Sequential(
                nn.Linear(width, config.expert_dim), nn.GELU(), nn.Dropout(config.dropout),
                nn.Linear(config.expert_dim, config.expert_dim), nn.GELU(),
            ) for _ in range(config.num_experts)
        )
        self.gates = nn.Linear(width, (Z_TASKS + HORIZONS) * config.num_experts)
        self.gmm = _TaskHeads(Z_TASKS, config.expert_dim, 3 * config.num_components)
        self.tree = _TaskHeads(HORIZONS, config.expert_dim, 1 + 2 * config.tree_depth)

    def encode(self, x: Tensor, distances: Tensor, padding_mask: Tensor) -> Tensor:
        """Return [batch, d_model] at the most recent observed day.

        distances and padding_mask have shape [batch, time]. Distance 1 is
        the last session before the first forecast day. True means padding.
        """
        if x.ndim != 3 or x.shape[-1] != self.config.input_dim or not 1 <= x.size(1) <= MAX_TOKENS:
            raise ValueError("Expected x of shape [batch, 1..1440, input_dim]")
        if (x.shape[:2] != distances.shape or distances.shape != padding_mask.shape
                or padding_mask.dtype != torch.bool):
            raise ValueError("Expected distances and a boolean padding_mask of shape [batch, time]")
        age = distances.float().masked_fill(padding_mask, 0.0)
        phase = 2.0 * math.pi * (age.unsqueeze(-1) / self.periods)
        # Every cycle repeats after 360 days. Include linear age to separate years.
        position = torch.cat((phase.sin(), phase.cos(), age.unsqueeze(-1) / MAX_TOKENS), dim=-1)
        h = self.features(x.masked_fill(padding_mask.unsqueeze(-1), 0.0)) + self.position(position)
        for layer in self.layers:
            h = layer(h, src_key_padding_mask=padding_mask)
        newest = age.masked_fill(padding_mask, torch.inf).argmin(dim=1)
        return self.norm(h[torch.arange(h.size(0), device=h.device), newest])

    def forward(self, x: Tensor, distances: Tensor, padding_mask: Tensor) -> dict[str, Tensor]:
        embedding = self.encode(x, distances, padding_mask)
        experts = torch.stack([expert(embedding) for expert in self.experts], dim=1)
        gates = self.gates(embedding).reshape(x.size(0), Z_TASKS + HORIZONS, self.config.num_experts)
        tasks = torch.bmm(gates.softmax(-1), experts)
        # Mixture parameters are shaped [batch, horizon, Z window, component].
        params = self.gmm(tasks[:, :Z_TASKS]).reshape(x.size(0), HORIZONS, len(Z_WINDOWS), -1)
        logits, means, scale_params = params.float().chunk(3, dim=-1)
        tree = self.tree(tasks[:, Z_TASKS:]).float()
        return {
            "embedding": embedding,
            "mixture_logits": logits,
            "means": means,
            "scales": F.softplus(scale_params) + 1e-3,
            "up_logits": tree[..., 0],
            "continuation_logits": tree[..., 1:].reshape(x.size(0), HORIZONS, 2, -1),
        }


def gmm_cdf(outputs: dict[str, Tensor], value: float | Tensor) -> Tensor:
    """P(Z <= value) per [batch, horizon, window], with scalar or broadcastable value."""
    means = outputs["means"]
    value = torch.as_tensor(value, device=means.device, dtype=means.dtype)
    z = (value.unsqueeze(-1) - means) / outputs["scales"]
    return (outputs["mixture_logits"].softmax(-1) * (0.5 * torch.erfc(-z / math.sqrt(2)))).sum(-1)


def _tree_log_probs(outputs: dict[str, Tensor]) -> tuple[Tensor, Tensor, Tensor]:
    root = outputs["up_logits"].float()
    nodes = outputs["continuation_logits"].float()
    directions = F.logsigmoid(torch.stack((root, -root), dim=-1))
    tails = directions.unsqueeze(-1) + F.logsigmoid(nodes).cumsum(dim=-1)
    # Reach a level by taking every preceding right branch, then stop left.
    # At maximum depth all remaining mass goes into an open-ended tail.
    reached = torch.cat((directions.unsqueeze(-1), tails), dim=-1)
    leaves = reached + F.pad(F.logsigmoid(-nodes), (0, 1))
    return directions, tails, leaves


def tree_probabilities(outputs: dict[str, Tensor]) -> dict[str, Tensor]:
    """Unconditional probabilities for the up (r >= 0) and down (r < 0) branches.

    directions[..., side] gives the total branch probability. tails[..., side, j]
    requires |r| >= (j+1)*0.001 in that direction. leaves[..., side, j] gives
    the mass in [j*0.001, (j+1)*0.001) by magnitude, with no upper bound for
    the final leaf. Summing all leaves over the two directions yields one.
    """
    directions, tails, leaves = _tree_log_probs(outputs)
    return {"directions": directions.exp(), "tails": tails.exp(), "leaves": leaves.exp()}


def _masked_mean(values: Tensor, valid: Tensor) -> Tensor:
    return values.masked_fill(~valid, 0).sum() / valid.sum().clamp_min(1)


def losses(outputs: dict[str, Tensor], z_targets: Tensor, return_targets: Tensor,
           z_weight: float = 1.0, return_weight: float = 1.0) -> dict[str, Tensor]:
    """Negative log likelihoods for [B,7,4] Z and [B,7] decimal return targets.

    Nonfinite labels are masked independently before any arithmetic so a
    missing horizon or zero historical standard deviation cannot poison gradients.
    """
    means = outputs["means"]
    if z_targets.shape != means.shape[:-1] or return_targets.shape != outputs["up_logits"].shape:
        raise ValueError("Expected Z [batch,7,4] and returns [batch,7] matching model output")
    valid_z = torch.isfinite(z_targets)
    z = z_targets.float().masked_fill(~valid_z, 0).unsqueeze(-1)
    scale = outputs["scales"]
    normal_logp = -0.5 * ((z - means) / scale).square() - scale.log() - 0.5 * math.log(2 * math.pi)
    logp = torch.logsumexp(outputs["mixture_logits"].log_softmax(-1) + normal_logp, dim=-1)
    gmm_nll = _masked_mean(-logp, valid_z)

    valid_r = torch.isfinite(return_targets)
    r = return_targets.float().masked_fill(~valid_r, 0)
    _, _, leaves = _tree_log_probs(outputs)
    depth = leaves.size(-1) - 1
    # Compare to explicit cutpoints to avoid rounding a boundary down via floor(r / step).
    bounds = torch.arange(1, depth + 1, device=r.device, dtype=r.dtype) / round(1 / RETURN_STEP)
    bucket = (r.abs().unsqueeze(-1) >= bounds).sum(dim=-1)
    index = (r < 0).long() * (depth + 1) + bucket
    chosen = leaves.flatten(-2).gather(-1, index.unsqueeze(-1)).squeeze(-1)
    tree_nll = _masked_mean(-chosen, valid_r)
    return {"loss": z_weight * gmm_nll + return_weight * tree_nll,
            "gmm_nll": gmm_nll, "tree_nll": tree_nll}
