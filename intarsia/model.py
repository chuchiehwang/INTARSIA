# ruff: noqa: I001
from __future__ import annotations

import gc
import logging
from collections.abc import Callable
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from .preprocessing import (
    load_embryo_arrays,
    load_prepared_arrays,
    preflight_dlpfc,
    preflight_embryo,
    preflight_merfish,
    preflight_mousebrain,
    preflight_multitech,
    preflight_prepared,
    prepare_dlpfc,
    prepare_merfish,
    prepare_mousebrain,
    prepare_multitech,
)
from .graph import build_cached_fusion_prior, build_fusion_prior, disabled_prior
from .mnn import (
    approximate_mnn_aware_triplets,
    approximate_mnn_triplets,
    exact_mnn_aware_triplets,
    exact_mnn_triplets,
)
from .net import (
    DualStreamGATEncoder,
    FixedEdgePriorLookup,
    ProjectionModelWithDecoder,
    SameSliceRandomSampler,
    full_reconstruction_loss,
    prepare_slice_views,
    prepare_views,
    random_negative_contrastive_loss,
    slice_reconstruction_loss,
    staligner_triplet_loss,
)
from .utils import choose_device, set_seed

logger = logging.getLogger(__name__)

TRIPLET_GRADIENT_CHUNK = 100_000


def _build_model(
    data: dict, prior_lookup: FixedEdgePriorLookup | None, config: dict, device: torch.device
) -> ProjectionModelWithDecoder:
    encoder = DualStreamGATEncoder(
        in_channels=data["features"].shape[1],
        out_channels=int(config["num_hidden"]),
        prior_lookup=prior_lookup,
        hidden_channels=int(config["gat_hidden"]),
        n_heads=int(config["gat_heads"]),
        prior_mix_gamma=float(config["prior_mix_gamma"]),
        prior_temperature=float(config["prior_temperature"]),
    )
    return ProjectionModelWithDecoder(
        encoder=encoder,
        num_hidden=int(config["num_hidden"]),
        num_proj_hidden=int(config["num_proj_hidden"]),
        num_gene=data["features"].shape[1],
        num_slices=len(config["slices"]),
        tau=float(config["tau"]),
        slice_emb_dim=int(config["slice_embedding_dim"]),
        decoder_hidden=int(config["decoder_hidden"]),
        decoder_heads=int(config["decoder_heads"]),
    ).to(device=device, dtype=torch.float32)


def _encode(
    model: ProjectionModelWithDecoder,
    x: torch.Tensor,
    edge_index: torch.Tensor,
    use_checkpoint: bool,
) -> torch.Tensor:
    if use_checkpoint and torch.is_grad_enabled():
        return checkpoint(model.encoder, x, edge_index, use_reentrant=False)
    return model.encoder(x, edge_index)


def _decoder(
    model: ProjectionModelWithDecoder,
    embedding: torch.Tensor,
    edge_index: torch.Tensor,
    slice_labels: torch.Tensor,
    use_checkpoint: bool,
) -> torch.Tensor:
    if use_checkpoint and torch.is_grad_enabled():
        return checkpoint(
            model.gene_decoder,
            embedding,
            edge_index,
            slice_labels,
            use_reentrant=False,
        )
    return model.gene_decoder(embedding, edge_index, slice_labels)


def _projected_masked(
    model,
    x: torch.Tensor,
    edge_index: torch.Tensor,
    keep: torch.Tensor,
    use_checkpoint: bool,
):
    def operation(local_x, local_edge, local_keep):
        masked = local_x * local_keep.unsqueeze(0)
        return model.project(model.encoder(masked, local_edge))

    if use_checkpoint and torch.is_grad_enabled():
        return checkpoint(operation, x, edge_index, keep, use_reentrant=False)
    return operation(x, edge_index, keep)


def _set_encoder_prior_lookup(model, prior_lookup) -> None:
    for head in model.encoder.gat_layer.heads:
        object.__setattr__(head, "_prior_lookup", prior_lookup)


def _build_slice_batches(
    data: dict, prior_values: np.ndarray | None, device: torch.device
) -> list[dict]:
    global_row, global_col = data["edge_index"]
    batches = []
    for code, metadata_row in enumerate(data["metadata"]["samples"]):
        start = int(metadata_row["offset_start"])
        stop = int(metadata_row["offset_stop"])
        selected = (global_row >= start) & (global_row < stop)
        if not np.all((global_col[selected] >= start) & (global_col[selected] < stop)):
            raise ValueError("A candidate graph edge crosses slice boundaries")
        local_edge_numpy = np.ascontiguousarray(
            data["edge_index"][:, selected] - start, dtype=np.int64
        )
        local_probability_numpy = np.ascontiguousarray(
            data["edge_probability"][selected], dtype=np.float32
        )
        local_edge_cpu = torch.from_numpy(local_edge_numpy)
        lookup = None
        if prior_values is not None:
            local_prior = np.ascontiguousarray(prior_values[selected], dtype=np.float32)
            lookup = FixedEdgePriorLookup(
                local_edge_cpu, torch.from_numpy(local_prior), stop - start
            ).to(device)
        batches.append(
            {
                "code": int(code),
                "start": start,
                "stop": stop,
                "num_nodes": stop - start,
                "edge_index": local_edge_cpu.to(device=device),
                "edge_probability": torch.from_numpy(local_probability_numpy).to(device=device),
                "prior_lookup": lookup,
            }
        )
    covered = sum(batch["num_nodes"] for batch in batches)
    if covered != data["features"].shape[0]:
        raise ValueError("Slice offsets do not cover every prepared cell")
    return batches


def _infer_all_slices(
    model: ProjectionModelWithDecoder, features: torch.Tensor, batches: list[dict], num_hidden: int
) -> np.ndarray:
    embedding = np.empty((features.size(0), int(num_hidden)), dtype=np.float32)
    model.eval()
    with torch.no_grad():
        for batch in batches:
            _set_encoder_prior_lookup(model, batch["prior_lookup"])
            local = model.encoder(
                features[batch["start"] : batch["stop"]],
                batch["edge_index"],
            )
            embedding[batch["start"] : batch["stop"]] = (
                local.detach().cpu().numpy().astype(np.float32, copy=False)
            )
            del local
    return embedding


def _triplet_embedding_gradient(
    clean_embedding,
    indices,
    *,
    margin,
    device,
    chunk_size,
):
    anchor, positive, negative = indices
    count = int(anchor.numel())
    if count == 0:
        raise RuntimeError("MNN triplet set is empty")
    leaf = (
        torch.as_tensor(clean_embedding, dtype=torch.float32, device=device)
        .detach()
        .requires_grad_(True)
    )
    total_sum = 0.0
    used_chunk = max(int(chunk_size), 1)
    for start in range(0, count, used_chunk):
        stop = min(start + used_chunk, count)
        local_sum = F.triplet_margin_loss(
            leaf[anchor[start:stop]],
            leaf[positive[start:stop]],
            leaf[negative[start:stop]],
            margin=float(margin),
            p=2.0,
            reduction="sum",
        )
        total_sum += float(local_sum.detach())
        (local_sum / float(count)).backward()
    gradient = leaf.grad.detach()
    mean_loss = total_sum / float(count)
    del leaf
    return mean_loss, gradient


def _start_training(config):
    set_seed(int(config["seed"]))
    device = choose_device(str(config["device"]))
    output = Path(config["output_root"]) / config["run_name"]
    output.mkdir(parents=True, exist_ok=False)
    if device.type == "cuda":
        torch.cuda.set_device(device)
        torch.empty(0, device=device)
        torch.cuda.empty_cache()
    return device, output


def _record_epoch(config, row, on_epoch):
    epoch = row["epoch"]
    if on_epoch is not None:
        on_epoch(epoch)
    if epoch == 1 or epoch % max(int(config.get("print_every", 20)), 1) == 0:
        logger.info(
            "epoch=%04d total=%.5f recon=%.5f intra=%.5f mnn=%.5f",
            epoch,
            row["total_loss"],
            row["reconstruction_loss"],
            row["intra_loss"],
            row["mnn_triplet_loss"],
        )


def _save_training(output, data, model, optimizer, embedding, projected, loss_rows):
    np.save(output / "encoder_embedding.npy", embedding)
    np.save(output / "projected_embedding.npy", projected)
    np.save(output / "barcodes.npy", data["barcodes"])
    np.save(output / "slice_labels.npy", data["slice_codes"])
    np.save(output / "spatial.npy", data["spatial"])
    loss_history = pd.DataFrame(loss_rows)
    loss_history.to_csv(output / "loss_history.csv", index=False)
    return {
        "model": model,
        "optimizer": optimizer,
        "embedding": embedding,
        "projected_embedding": projected,
        "loss_history": loss_history,
        "data": data,
        "output": output,
    }


def train_sequential(config, prepared, build_triplets, on_epoch=None) -> dict:
    """Accumulate gradients across slices before each optimizer step."""
    data, prior_values = prepared
    device, output = _start_training(config)
    features = torch.as_tensor(np.asarray(data["features"]), dtype=torch.float32, device=device)
    prior = prior_values if config["prior_mix_gamma"] else None
    batches = _build_slice_batches(data, prior, device)
    model = _build_model(data, batches[0]["prior_lookup"], config, device)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=float(config["learning_rate"]),
        weight_decay=float(config["weight_decay"]),
    )
    sampler = SameSliceRandomSampler(data["slice_codes"], num_nodes=features.size(0))
    use_checkpoint = bool(config.get("activation_checkpointing", True))
    negative_seed_base = int(config["negative_random_seed"])
    mnn_triplets = None
    refresh_number = 0
    loss_rows = []

    if device.type == "cuda":
        torch.cuda.empty_cache()

    for epoch in range(1, int(config["epochs"]) + 1):
        intra_active = bool(config["intra_enabled"]) and epoch > int(config["intra_warmup_epochs"])
        triplet_active = bool(config["mnn_enabled"]) and epoch > int(config["mnn_pretrain_epochs"])

        if triplet_active and (
            mnn_triplets is None
            or (epoch - int(config["mnn_pretrain_epochs"]) - 1)
            % int(config["mnn_refresh_interval"])
            == 0
        ):
            clean_cpu = _infer_all_slices(model, features, batches, config["num_hidden"])
            triplets = build_triplets(clean_cpu, data["slice_codes"], config, refresh_number)
            mnn_triplets = triplets.to_torch(device)
            refresh_number += 1
            del clean_cpu
            gc.collect()

        set_seed(int(config["forward_seed_base"]) + epoch)
        model.train()
        optimizer.zero_grad(set_to_none=True)
        reconstruction_value = 0.0
        intra_value = 0.0
        triplet_value = 0.0
        clean_for_triplet = (
            np.empty(
                (features.size(0), int(config["num_hidden"])),
                dtype=np.float32,
            )
            if triplet_active
            else None
        )

        # Backpropagate each slice mean separately to release its computation graph.
        for batch in batches:
            _set_encoder_prior_lookup(model, batch["prior_lookup"])
            start, stop = batch["start"], batch["stop"]
            local_features = features[start:stop]
            local_labels = torch.full(
                (batch["num_nodes"],),
                batch["code"],
                dtype=torch.long,
                device=device,
            )
            clean = _encode(model, local_features, batch["edge_index"], use_checkpoint)
            if clean_for_triplet is not None:
                clean_for_triplet[start:stop] = (
                    clean.detach().cpu().numpy().astype(np.float32, copy=False)
                )
            reconstructed = _decoder(
                model,
                clean,
                batch["edge_index"],
                local_labels,
                use_checkpoint,
            )
            local_reconstruction = slice_reconstruction_loss(
                local_features, reconstructed, local_labels
            )
            reconstruction_value += float(local_reconstruction.detach())
            (float(config["coefficient_reconstruction"]) * local_reconstruction).backward()
            del clean, reconstructed, local_reconstruction, local_labels

        if intra_active:
            edge1, edge2, keep1, keep2 = prepare_slice_views(config, epoch, batches, features)
            sampled = sampler.sample(negative_seed_base + epoch)
            sampler.validate(sampled)
            total_nodes = float(features.size(0))
            for position, batch in enumerate(batches):
                _set_encoder_prior_lookup(model, batch["prior_lookup"])
                start, stop = batch["start"], batch["stop"]
                local_features = features[start:stop]
                local_sampled_numpy = np.ascontiguousarray(
                    sampled.indices[:, :, start:stop] - start,
                    dtype=np.int64,
                )
                local_sampled = torch.from_numpy(local_sampled_numpy).to(device=device)
                z1 = _projected_masked(
                    model,
                    local_features,
                    edge1[position],
                    keep1,
                    use_checkpoint,
                )
                z2 = _projected_masked(
                    model,
                    local_features,
                    edge2[position],
                    keep2,
                    use_checkpoint,
                )
                local_intra = random_negative_contrastive_loss(
                    model, z1, z2, batch["edge_index"], local_sampled
                )
                slice_weight = batch["num_nodes"] / total_nodes
                intra_value += slice_weight * float(local_intra.detach())
                (slice_weight * local_intra).backward()
                del z1, z2, local_intra, local_sampled
            del edge1, edge2, keep1, keep2, sampled

        # Compute triplet gradients globally, then backpropagate one slice at a time.
        if triplet_active:
            triplet_value, embedding_gradient = _triplet_embedding_gradient(
                clean_for_triplet,
                mnn_triplets,
                margin=float(config["mnn_margin"]),
                device=device,
                chunk_size=TRIPLET_GRADIENT_CHUNK,
            )
            triplet_weight = float(config["mnn_triplet_weight"])
            for batch in batches:
                _set_encoder_prior_lookup(model, batch["prior_lookup"])
                start, stop = batch["start"], batch["stop"]
                local_clean = _encode(
                    model,
                    features[start:stop],
                    batch["edge_index"],
                    use_checkpoint,
                )
                torch.autograd.backward(
                    local_clean,
                    embedding_gradient[start:stop] * triplet_weight,
                )
                del local_clean
            del embedding_gradient, clean_for_triplet

        optimizer.step()
        total_value = (
            float(config["coefficient_reconstruction"]) * reconstruction_value
            + intra_value
            + float(config["mnn_triplet_weight"]) * triplet_value
        )
        loss_rows.append(
            {
                "epoch": epoch,
                "total_loss": total_value,
                "reconstruction_loss": reconstruction_value,
                "intra_loss": intra_value,
                "mnn_triplet_loss": triplet_value,
            }
        )
        _record_epoch(config, loss_rows[-1], on_epoch)

    embedding = _infer_all_slices(model, features, batches, config["num_hidden"])
    projected = np.empty_like(embedding, dtype=np.float32)
    model.eval()
    with torch.no_grad():
        for batch in batches:
            start, stop = batch["start"], batch["stop"]
            local = torch.as_tensor(embedding[start:stop], dtype=torch.float32, device=device)
            projected[start:stop] = (
                model.project(local).cpu().numpy().astype(np.float32, copy=False)
            )
            del local

    return _save_training(output, data, model, optimizer, embedding, projected, loss_rows)


def _projected(
    model: ProjectionModelWithDecoder,
    x: torch.Tensor,
    edge_index: torch.Tensor,
    use_checkpoint: bool,
) -> torch.Tensor:
    def operation(local_x, local_edge):
        return model.project(model.encoder(local_x, local_edge))

    if use_checkpoint and torch.is_grad_enabled():
        return checkpoint(operation, x, edge_index, use_reentrant=False)
    return operation(x, edge_index)


def train_full_batch(config, prepared, build_triplets, on_epoch=None) -> dict:
    """Train on all slices at once; used for Xenium."""
    data, _ = prepared
    device, output = _start_training(config)
    edge_index = torch.as_tensor(data["edge_index"], dtype=torch.long, device=device)
    edge_probability = torch.as_tensor(data["edge_probability"], dtype=torch.float32, device=device)
    slice_labels = torch.as_tensor(data["slice_codes"], dtype=torch.long, device=device)
    features = torch.as_tensor(np.asarray(data["features"]), dtype=torch.float32, device=device)
    model = _build_model(data, None, config, device)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=float(config["learning_rate"]),
        weight_decay=float(config["weight_decay"]),
    )
    sampler = SameSliceRandomSampler(data["slice_codes"], num_nodes=features.size(0))
    use_checkpoint = bool(config.get("activation_checkpointing", True))
    negative_seed_base = int(config["negative_random_seed"])
    mnn_triplets = None
    refresh_number = 0
    loss_rows = []

    for epoch in range(1, int(config["epochs"]) + 1):
        intra_active = bool(config["intra_enabled"]) and epoch > int(config["intra_warmup_epochs"])
        triplet_active = bool(config["mnn_enabled"]) and epoch > int(config["mnn_pretrain_epochs"])
        if triplet_active and (
            mnn_triplets is None
            or (epoch - int(config["mnn_pretrain_epochs"]) - 1)
            % int(config["mnn_refresh_interval"])
            == 0
        ):
            model.eval()
            with torch.no_grad():
                clean_cpu = model.encoder(features, edge_index).cpu().numpy()
            triplets = build_triplets(clean_cpu, data["slice_codes"], config, refresh_number)
            mnn_triplets = triplets.to_torch(device)
            refresh_number += 1
            del clean_cpu
            gc.collect()

        views = None
        if intra_active:
            views = prepare_views(config, epoch, edge_index, edge_probability, features)
        set_seed(int(config["forward_seed_base"]) + epoch)
        model.train()
        optimizer.zero_grad(set_to_none=True)
        clean = _encode(model, features, edge_index, use_checkpoint)
        reconstructed = _decoder(model, clean, edge_index, slice_labels, use_checkpoint)
        reconstruction = full_reconstruction_loss(features, reconstructed, slice_labels)
        if intra_active:
            edge1, edge2, x1, x2 = views
            z1 = _projected(model, x1, edge1, use_checkpoint)
            z2 = _projected(model, x2, edge2, use_checkpoint)
            sampled = sampler.sample(negative_seed_base + epoch)
            sampler.validate(sampled)
            sampled_torch = sampled.to_torch(device)
            intra = random_negative_contrastive_loss(model, z1, z2, edge_index, sampled_torch)
        else:
            intra = reconstruction.new_zeros(())
        if triplet_active:
            triplet_loss = staligner_triplet_loss(
                clean, mnn_triplets, margin=float(config["mnn_margin"])
            )
        else:
            triplet_loss = reconstruction.new_zeros(())
        total = float(config["coefficient_reconstruction"]) * reconstruction
        if intra_active:
            total = total + intra
        if triplet_active:
            total = total + float(config["mnn_triplet_weight"]) * triplet_loss
        total.backward()
        optimizer.step()
        loss_rows.append(
            {
                "epoch": epoch,
                "total_loss": float(total.detach()),
                "reconstruction_loss": float(reconstruction.detach()),
                "intra_loss": float(intra.detach()),
                "mnn_triplet_loss": float(triplet_loss.detach()),
            }
        )
        _record_epoch(config, loss_rows[-1], on_epoch)

    model.eval()
    with torch.no_grad():
        embedding_tensor = model.encoder(features, edge_index)
        projected_tensor = model.project(embedding_tensor)
    embedding = embedding_tensor.cpu().numpy().astype(np.float32, copy=False)
    projected = projected_tensor.cpu().numpy().astype(np.float32, copy=False)
    return _save_training(output, data, model, optimizer, embedding, projected, loss_rows)


class Workflow(NamedTuple):
    """Dataset-specific loading, prior, triplet mining and training functions."""

    preflight: Callable
    load: Callable
    prior: Callable
    triplets: Callable | None
    train: Callable = train_sequential


WORKFLOWS = {
    "dlpfc": Workflow(preflight_dlpfc, prepare_dlpfc, build_fusion_prior, exact_mnn_triplets),
    "multitech": Workflow(
        preflight_multitech, prepare_multitech, build_fusion_prior, exact_mnn_triplets
    ),
    "merfish": Workflow(preflight_merfish, prepare_merfish, build_fusion_prior, exact_mnn_triplets),
    "mousebrain": Workflow(
        preflight_mousebrain,
        prepare_mousebrain,
        build_fusion_prior,
        exact_mnn_aware_triplets,
    ),
    "embryo": Workflow(
        preflight_embryo,
        load_embryo_arrays,
        disabled_prior,
        approximate_mnn_aware_triplets,
    ),
    "xenium": Workflow(
        preflight_prepared,
        load_prepared_arrays,
        disabled_prior,
        approximate_mnn_triplets,
        train_full_batch,
    ),
    "visium_hd": Workflow(
        preflight_prepared, load_prepared_arrays, build_cached_fusion_prior, None
    ),
}
