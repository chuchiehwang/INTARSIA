from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.utils import add_remaining_self_loops, softmax


class FixedEdgePriorLookup(nn.Module):
    """Map a sampled edge back to its fixed attention prior."""

    def __init__(self, edge_index: torch.Tensor, values: torch.Tensor, num_nodes: int) -> None:
        super().__init__()
        if edge_index.shape[0] != 2 or edge_index.shape[1] != values.numel():
            raise ValueError("edge_index/values shape mismatch")
        row, col = edge_index.detach().cpu().long()
        values = values.detach().cpu()
        nonself = row != col
        row, col, values = row[nonself], col[nonself], values[nonself]
        loop = torch.arange(num_nodes, dtype=torch.long)
        row = torch.cat([row, loop])
        col = torch.cat([col, loop])
        values = torch.cat([values, torch.zeros(num_nodes, dtype=values.dtype)])
        keys = row * int(num_nodes) + col
        order = torch.argsort(keys)
        keys, values = keys[order], values[order]
        if keys.numel() != torch.unique_consecutive(keys).numel():
            raise ValueError("fixed prior graph contains duplicate directed edges")
        self.num_nodes = int(num_nodes)
        self.register_buffer("_keys", keys, persistent=False)
        self.register_buffer("_values", values, persistent=False)

    def forward(self, edge_index: torch.Tensor) -> torch.Tensor:
        row, col = edge_index
        keys = row * self.num_nodes + col
        positions = torch.searchsorted(self._keys, keys)
        safe = positions.clamp_max(self._keys.numel() - 1)
        valid = (positions < self._keys.numel()) & (self._keys[safe] == keys)
        if not bool(valid.all()):
            missing = keys[~valid][:10].detach().cpu().tolist()
            raise KeyError(f"augmented edge is absent from fixed candidate graph: {missing}")
        return self._values[safe].detach()


class DualStreamGATSingleHead(nn.Module):
    """Mix learned attention with a fixed gene and image prior."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        prior_lookup: FixedEdgePriorLookup | None,
        prior_mix_gamma: float = 0.2,
        prior_temperature: float = 1.0,
    ):
        super().__init__()
        if not 0.0 <= prior_mix_gamma <= 1.0:
            raise ValueError("prior_mix_gamma must be in [0, 1]")
        if prior_temperature <= 0:
            raise ValueError("prior_temperature must be positive")
        self.linear = nn.Linear(in_channels, out_channels)
        self.v_0 = nn.Parameter(torch.Tensor(out_channels, 1))
        self.v_1 = nn.Parameter(torch.Tensor(out_channels, 1))
        self.prior_mix_gamma = float(prior_mix_gamma)
        self.prior_temperature = float(prior_temperature)

        object.__setattr__(self, "_prior_lookup", prior_lookup)

        limit = np.sqrt(6 / (in_channels + out_channels))
        nn.init.uniform_(self.linear.weight, -limit, limit)
        nn.init.zeros_(self.linear.bias)
        attention_limit = np.sqrt(6 / (out_channels + 1))
        nn.init.uniform_(self.v_0, -attention_limit, attention_limit)
        nn.init.uniform_(self.v_1, -attention_limit, attention_limit)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        edge_index, _ = add_remaining_self_loops(edge_index, num_nodes=x.size(0))
        row, col = edge_index
        node_features = self.linear(x)
        feature_0 = torch.matmul(node_features, self.v_0).squeeze(1)
        feature_1 = torch.matmul(node_features, self.v_1).squeeze(1)
        raw = feature_0[row] + feature_1[col]
        base = torch.sigmoid(raw) - 0.5
        node_attention = softmax(base, row, num_nodes=x.size(0))

        if self.prior_mix_gamma != 0.0:
            prior_score = self._prior_lookup(edge_index).to(device=base.device, dtype=base.dtype)
            prior_attention = softmax(
                prior_score / self.prior_temperature,
                row,
                num_nodes=x.size(0),
            )
            gamma = self.prior_mix_gamma
            final_attention = (1.0 - gamma) * node_attention + gamma * prior_attention
        else:
            final_attention = node_attention

        output = torch.zeros_like(node_features)
        output.index_add_(0, row, final_attention.unsqueeze(1) * node_features[col])
        return output


class DualStreamGATMultiHead(nn.Module):
    """Concatenate several prior-guided attention heads."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        prior_lookup: FixedEdgePriorLookup | None,
        n_heads: int = 1,
        prior_mix_gamma: float = 0.2,
        prior_temperature: float = 1.0,
    ) -> None:
        super().__init__()
        if n_heads < 1 or out_channels % n_heads:
            raise ValueError("hidden dimension must be divisible by a positive number of heads")
        head_channels = out_channels // n_heads
        self.heads = nn.ModuleList(
            [
                DualStreamGATSingleHead(
                    in_channels,
                    head_channels,
                    prior_lookup,
                    prior_mix_gamma=prior_mix_gamma,
                    prior_temperature=prior_temperature,
                )
                for _ in range(n_heads)
            ]
        )

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        outputs = [head(x, edge_index) for head in self.heads]
        return torch.cat(outputs, dim=1)


class DualStreamGATEncoder(nn.Module):
    """Graph attention layer followed by a linear map to the embedding."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        prior_lookup: FixedEdgePriorLookup | None,
        hidden_channels: int = 512,
        n_heads: int = 1,
        prior_mix_gamma: float = 0.2,
        prior_temperature: float = 1.0,
    ) -> None:
        super().__init__()
        self.gat_layer = DualStreamGATMultiHead(
            in_channels,
            hidden_channels,
            prior_lookup,
            n_heads=n_heads,
            prior_mix_gamma=prior_mix_gamma,
            prior_temperature=prior_temperature,
        )
        self.dense_layer = nn.Linear(hidden_channels, out_channels)
        limit = np.sqrt(6 / (hidden_channels + out_channels))
        nn.init.uniform_(self.dense_layer.weight, -limit, limit)
        nn.init.zeros_(self.dense_layer.bias)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        return self.dense_layer(F.elu(self.gat_layer(x, edge_index)))


class GeneDecoder(torch.nn.Module):
    """Reconstruct expression from cell and slice embeddings."""

    def __init__(
        self,
        num_hidden: int,
        num_gene: int,
        num_slices: int,
        slice_emb_dim: int = 4,
        decoder_hidden: int = 512,
        decoder_heads: int = 1,
    ) -> None:
        super().__init__()
        self.slice_embedding = nn.Embedding(num_slices, slice_emb_dim)
        self.gat_layer = DualStreamGATMultiHead(
            num_hidden + slice_emb_dim,
            decoder_hidden,
            n_heads=decoder_heads,
            prior_lookup=None,
            prior_mix_gamma=0.0,
        )
        self.dense_layer = nn.Linear(decoder_hidden, num_gene)

        limit = np.sqrt(6 / (decoder_hidden + num_gene))
        nn.init.uniform_(self.dense_layer.weight, -limit, limit)
        nn.init.zeros_(self.dense_layer.bias)

    def forward(
        self, z: torch.Tensor, edge_index: torch.Tensor, slice_labels: torch.Tensor
    ) -> torch.Tensor:
        slice_embedding = self.slice_embedding(slice_labels)
        hidden = torch.cat([z, slice_embedding], dim=1)
        hidden = F.elu(self.gat_layer(hidden, edge_index))
        return self.dense_layer(hidden)


class ProjectionModel(torch.nn.Module):
    """Encoder with a two-layer projection head for contrastive learning."""

    def __init__(
        self,
        encoder: nn.Module,
        num_hidden: int,
        num_proj_hidden: int,
        tau: float = 0.5,
    ) -> None:
        super().__init__()
        self.encoder = encoder
        self.tau = tau
        self.fc1 = torch.nn.Linear(num_hidden, num_proj_hidden)
        self.fc2 = torch.nn.Linear(num_proj_hidden, num_hidden)

    def project(self, embedding: torch.Tensor) -> torch.Tensor:
        embedding = F.elu(self.fc1(embedding))
        return self.fc2(embedding)


class ProjectionModelWithDecoder(ProjectionModel):
    """Projection model with a slice-aware expression decoder."""

    def __init__(
        self,
        encoder: nn.Module,
        num_hidden: int,
        num_proj_hidden: int,
        num_gene: int,
        num_slices: int,
        tau: float = 0.5,
        slice_emb_dim: int = 4,
        decoder_hidden: int = 512,
        decoder_heads: int = 1,
    ) -> None:
        super().__init__(encoder, num_hidden, num_proj_hidden, tau)
        self.gene_decoder = GeneDecoder(
            num_hidden,
            num_gene,
            num_slices,
            slice_emb_dim=slice_emb_dim,
            decoder_hidden=decoder_hidden,
            decoder_heads=decoder_heads,
        )


@dataclass(frozen=True)
class SampledTwoViewNegatives:
    # Axes are anchor view, negative view and anchor node.
    indices: np.ndarray

    def __post_init__(self) -> None:
        if self.indices.ndim != 3 or self.indices.shape[:2] != (2, 2):
            raise ValueError("negative indices must have shape [2, 2, num_nodes]")
        if self.indices.dtype != np.int64:
            raise TypeError("negative indices must be np.int64")

    def to_torch(self, device: torch.device) -> torch.Tensor:
        return torch.as_tensor(self.indices, dtype=torch.long, device=device)


class SameSliceRandomSampler:
    """Sample contrastive negatives within each slice."""

    def __init__(
        self,
        slice_codes: np.ndarray,
        *,
        num_nodes: int | None = None,
    ) -> None:
        slice_codes = np.asarray(slice_codes, dtype=np.int64)
        if slice_codes.ndim != 1:
            raise ValueError("slice_codes must be one-dimensional")
        if num_nodes is None:
            num_nodes = int(slice_codes.size)
        if int(num_nodes) != int(slice_codes.size):
            raise ValueError("num_nodes and slice_codes length differ")
        if int(num_nodes) < 1:
            raise ValueError("at least one spot is required")

        self.num_nodes = int(num_nodes)
        self.slice_codes = slice_codes.copy()
        self.slice_pools = {
            int(code): np.flatnonzero(slice_codes == code).astype(np.int64, copy=False)
            for code in np.unique(slice_codes)
        }

    def _draw_one_category(self, rng: np.random.Generator) -> np.ndarray:
        result = np.empty(self.num_nodes, dtype=np.int64)
        for pool in self.slice_pools.values():
            result[pool] = pool[rng.integers(0, pool.size, size=pool.size)]
        return result

    def sample(self, random_seed: int) -> SampledTwoViewNegatives:
        rng = np.random.default_rng(int(random_seed))

        indices = np.stack([self._draw_one_category(rng) for _ in range(4)], axis=0).reshape(
            2, 2, self.num_nodes
        )
        return SampledTwoViewNegatives(indices=indices)

    def validate(self, sampled: SampledTwoViewNegatives) -> None:
        if sampled.indices.shape[2] != self.num_nodes:
            raise ValueError("sampled index count differs from num_nodes")
        for values in sampled.indices.reshape(4, self.num_nodes):
            if not np.array_equal(self.slice_codes[values], self.slice_codes):
                raise AssertionError("a sampled negative came from another slice")


def _directional_loss(
    anchor_embedding: torch.Tensor,
    other_embedding: torch.Tensor,
    positive_edge_index: torch.Tensor,
    same_view_negative: torch.Tensor,
    cross_view_negative: torch.Tensor,
    *,
    tau: float,
) -> torch.Tensor:
    if anchor_embedding.shape != other_embedding.shape:
        raise ValueError("the two view embeddings must have identical shape")
    if tau <= 0:
        raise ValueError("tau must be positive")
    num_nodes = anchor_embedding.size(0)
    if same_view_negative.shape != (num_nodes,) or cross_view_negative.shape != (num_nodes,):
        raise ValueError("each negative vector must have shape [num_nodes]")

    anchor = F.normalize(anchor_embedding, dim=1)
    other = F.normalize(other_embedding, dim=1)
    edge_index = positive_edge_index.to(device=anchor.device, dtype=torch.long)
    row, col = edge_index
    keep = row != col
    row, col = row[keep], col[keep]

    same_spot = torch.exp((anchor * other).sum(dim=1) / float(tau))
    same_neighbor_score = torch.exp((anchor[row] * anchor[col]).sum(dim=1) / float(tau))
    cross_neighbor_score = torch.exp((anchor[row] * other[col]).sum(dim=1) / float(tau))

    same_neighbor_sum = anchor.new_zeros(num_nodes)
    cross_neighbor_sum = anchor.new_zeros(num_nodes)
    same_neighbor_sum.index_add_(0, row, same_neighbor_score)
    cross_neighbor_sum.index_add_(0, row, cross_neighbor_score)
    degree = torch.bincount(row, minlength=num_nodes).to(dtype=anchor.dtype)

    positive = same_spot + same_neighbor_sum + cross_neighbor_sum
    positive_count = 2.0 * degree + 1.0

    same_negative_score = torch.exp((anchor * anchor[same_view_negative]).sum(dim=1) / float(tau))
    cross_negative_score = torch.exp((anchor * other[cross_view_negative]).sum(dim=1) / float(tau))
    denominator = positive + same_negative_score + cross_negative_score
    ratio = (positive / denominator) / positive_count
    tiny = torch.finfo(ratio.dtype).tiny
    return -torch.log(ratio.clamp_min(tiny))


def random_negative_contrastive_loss(
    model: torch.nn.Module,
    z1: torch.Tensor,
    z2: torch.Tensor,
    positive_edge_index: torch.Tensor,
    sampled_negatives: torch.Tensor,
) -> torch.Tensor:
    """Symmetric two-view contrastive loss with spatial neighbors as positives."""
    if sampled_negatives.dtype != torch.long:
        raise TypeError("sampled_negatives must be torch.long")
    if sampled_negatives.shape != (2, 2, z1.size(0)):
        raise ValueError("sampled_negatives must have shape [2, 2, num_nodes]")
    tau = float(model.tau)
    loss_1 = _directional_loss(
        z1,
        z2,
        positive_edge_index,
        sampled_negatives[0, 0],
        sampled_negatives[0, 1],
        tau=tau,
    )
    loss_2 = _directional_loss(
        z2,
        z1,
        positive_edge_index,
        sampled_negatives[1, 0],
        sampled_negatives[1, 1],
        tau=tau,
    )
    loss = 0.5 * (loss_1 + loss_2)
    return loss.mean()


def slice_reconstruction_loss(
    x: torch.Tensor, reconstructed: torch.Tensor, slice_labels: torch.Tensor
) -> torch.Tensor:
    """Sum over slices of the mean per-cell L2 reconstruction error."""
    error = torch.sqrt(torch.sum((x - reconstructed) ** 2, dim=1))
    return torch.stack(
        [error[slice_labels == code].mean() for code in torch.unique(slice_labels)]
    ).sum()


def full_reconstruction_loss(
    x: torch.Tensor, reconstructed: torch.Tensor, slice_labels: torch.Tensor
) -> torch.Tensor:
    # Same loss as above; vector_norm has a finite subgradient at zero.
    error = torch.linalg.vector_norm(x - reconstructed, ord=2, dim=1)
    return torch.stack(
        [error[slice_labels == code].mean() for code in torch.unique(slice_labels)]
    ).sum()


def staligner_triplet_loss(
    embedding: torch.Tensor,
    indices: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    *,
    margin: float = 1.0,
) -> torch.Tensor:
    """Triplet margin loss on mutual-nearest-neighbor anchors (STAligner)."""
    anchor, positive, negative = indices
    if not (anchor.dtype == positive.dtype == negative.dtype == torch.long):
        raise TypeError("triplet tensors must be torch.long indices")
    return F.triplet_margin_loss(
        embedding[anchor],
        embedding[positive],
        embedding[negative],
        margin=float(margin),
        p=2.0,
        reduction="mean",
    )


def edge_dropout(
    edge_index: torch.Tensor, probability: torch.Tensor, generator: torch.Generator
) -> torch.Tensor:
    row, col = edge_index
    upper = row < col
    undirected = edge_index[:, upper]
    local_probability = probability[upper]
    keep = (
        torch.rand(local_probability.numel(), device=probability.device, generator=generator)
        >= local_probability
    )
    retained = undirected[:, keep]
    return torch.cat([retained, retained.flip(0)], dim=1)


def feature_keep_mask(
    num_features: int,
    probability: float,
    generator: torch.Generator,
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    return (torch.rand(num_features, device=device, generator=generator) >= float(probability)).to(
        dtype=dtype
    )


def feature_dropout(
    x: torch.Tensor, probability: float, generator: torch.Generator
) -> torch.Tensor:
    keep = (torch.rand(x.size(1), device=x.device, generator=generator) >= float(probability)).to(
        dtype=x.dtype
    )
    return x * keep.unsqueeze(0)


def prepare_slice_views(config: dict, epoch: int, batches: list[dict], features: torch.Tensor):
    """Draw two augmented views per slice by edge and feature dropout."""
    generator = torch.Generator(device=features.device)
    generator.manual_seed(int(config["view_seed_base"]) + int(epoch))
    edge1 = [
        edge_dropout(batch["edge_index"], batch["edge_probability"], generator) for batch in batches
    ]
    edge2 = [
        edge_dropout(batch["edge_index"], batch["edge_probability"], generator) for batch in batches
    ]
    keep1 = feature_keep_mask(
        features.size(1),
        config["drop_feature_rate_1"],
        generator,
        device=features.device,
        dtype=features.dtype,
    )
    keep2 = feature_keep_mask(
        features.size(1),
        config["drop_feature_rate_2"],
        generator,
        device=features.device,
        dtype=features.dtype,
    )
    return edge1, edge2, keep1, keep2


def prepare_views(
    config: dict,
    epoch: int,
    edge_index: torch.Tensor,
    edge_probability: torch.Tensor,
    features: torch.Tensor,
):
    generator = torch.Generator(device=features.device)
    generator.manual_seed(int(config["view_seed_base"]) + int(epoch))
    edge1 = edge_dropout(edge_index, edge_probability, generator)
    edge2 = edge_dropout(edge_index, edge_probability, generator)
    x1 = feature_dropout(features, config["drop_feature_rate_1"], generator)
    x2 = feature_dropout(features, config["drop_feature_rate_2"], generator)
    return edge1, edge2, x1, x2
