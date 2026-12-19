from __future__ import annotations

# The cache worker loads NumPy before PyTorch for reproducible PCA.
# ruff: noqa: I001
import gc
import json
import logging
import os
import random
import subprocess
import sys
import time
from collections.abc import Sequence
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import anndata as ad
import h5py
import scanpy as sc
from anndata.utils import make_index_unique
from scipy import sparse
from scipy.sparse import csc_matrix, csr_matrix
from scipy.spatial import cKDTree
from sklearn.decomposition import IncrementalPCA, PCA
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits


if __name__ != "__main__":
    from .graph import build_spatial_knn_graph, gene_edge_probabilities
    from .utils import validate_training_config


logger = logging.getLogger(__name__)


UNI2H_EMBEDDING_DIM = 1536


def read_barcodes(path: str) -> np.ndarray:
    if path.endswith(".npy"):
        barcodes = np.load(path, allow_pickle=True)
    else:
        barcodes = pd.read_csv(path, header=None).iloc[:, 0].to_numpy()
    barcodes = np.asarray(barcodes)
    if barcodes.ndim == 2 and barcodes.shape[1] == 1:
        barcodes = np.squeeze(barcodes, axis=1)
    if barcodes.ndim != 1:
        raise ValueError("Image barcodes must be a one-dimensional array.")
    return barcodes.astype(str)


def load_image_embedding(adata: ad.AnnData, embedding_path: str, barcode_path: str) -> None:
    """Align UNI2-h features to ``adata.obs_names`` and store them in ``obsm``."""
    embedding = np.load(embedding_path)
    if embedding.ndim == 3:
        if embedding.shape[1] != 1:
            raise ValueError(f"Expected image features of shape (N, 1, D), got {embedding.shape}")
        embedding = np.squeeze(embedding, axis=1)
    barcodes = read_barcodes(barcode_path)
    if embedding.ndim != 2 or embedding.shape[0] != len(barcodes):
        raise ValueError("Image features and barcodes have different lengths")
    if not np.isfinite(embedding).all():
        raise ValueError("Image features contain NaN or Inf")
    if len(np.unique(barcodes)) != len(barcodes):
        raise ValueError("Image barcodes contain duplicates")

    target_barcodes = adata.obs_names.astype(str).to_numpy()
    if len(np.unique(target_barcodes)) != len(target_barcodes):
        raise ValueError("Expression barcodes contain duplicates")
    barcode_to_row = {barcode: i for i, barcode in enumerate(barcodes)}
    missing = [barcode for barcode in target_barcodes if barcode not in barcode_to_row]
    if missing:
        raise ValueError(f"{len(missing)} expression spots have no image features")
    order = np.asarray([barcode_to_row[barcode] for barcode in target_barcodes], dtype=np.int64)
    adata.obsm["image_feat"] = np.asarray(embedding[order], dtype=float)


def ensure_spatial_coordinates(adata: ad.AnnData, path: str) -> None:
    if "spatial" in adata.obsm:
        return

    spatial_dir = os.path.join(path, "spatial")
    candidates = [
        os.path.join(spatial_dir, "tissue_positions_list.txt"),
        os.path.join(spatial_dir, "tissue_positions_list.csv"),
        os.path.join(spatial_dir, "tissue_positions.csv"),
    ]
    coordinate_path = next(
        (candidate for candidate in candidates if os.path.exists(candidate)),
        None,
    )
    if coordinate_path is None:
        raise FileNotFoundError("No Visium tissue positions file was found under " + spatial_dir)

    positions = pd.read_csv(coordinate_path, header=None, index_col=0)
    if positions.shape[1] < 5:
        raise ValueError(
            "The tissue positions file must contain at least six columns: " + coordinate_path
        )

    missing = adata.obs_names.difference(positions.index.astype(str))
    if len(missing) > 0:
        raise ValueError(
            str(len(missing))
            + " expression barcodes are missing spatial coordinates in "
            + coordinate_path
        )

    positions.index = positions.index.astype(str)
    ordered = positions.loc[adata.obs_names]
    adata.obsm["spatial"] = ordered[[5, 4]].to_numpy(dtype=float)


def preprocess_hvg(adata: ad.AnnData, n_top_genes: int) -> None:
    """Select Seurat v3 HVGs on counts, then normalize and log-transform."""
    sc.pp.highly_variable_genes(adata, flavor="seurat_v3", n_top_genes=n_top_genes)
    sc.pp.normalize_total(adata, target_sum=1e4)
    sc.pp.log1p(adata)


def generate_gene_expr(adata: ad.AnnData, gene_names: Sequence[str]) -> np.ndarray:
    adata_vars = adata[:, gene_names]
    if isinstance(adata_vars.X, (csc_matrix, csr_matrix)):
        feat = adata_vars.X.toarray()
    else:
        feat = np.asarray(adata_vars.X)

    return feat


def read_preparation_metadata(prepared: Path) -> dict:
    path = prepared / "preparation_metadata.json"
    if not path.exists():
        raise FileNotFoundError(path)
    return json.loads(path.read_text(encoding="utf-8"))


def select_shared_genes(adata_list: Sequence[ad.AnnData]) -> list[str]:
    shared_genes = list(adata_list[0].var_names[adata_list[0].var["highly_variable"]])
    for adata in adata_list[1:]:
        current = set(adata.var_names[adata.var["highly_variable"]])
        shared_genes = [gene for gene in shared_genes if gene in current]
    return shared_genes


def merge_edge_parts(edge_parts: Sequence[np.ndarray]) -> np.ndarray:
    edge_index = np.concatenate(edge_parts, axis=1).astype(np.int64, copy=False)
    order = np.lexsort((edge_index[1], edge_index[0]))
    return np.ascontiguousarray(edge_index[:, order], dtype=np.int64)


# DLPFC (Maynard et al., 2021)
ALL_DLPFC_SLICES = [
    "151507",
    "151508",
    "151509",
    "151510",
    "151669",
    "151670",
    "151671",
    "151672",
    "151673",
    "151674",
    "151675",
    "151676",
]


def _validate_memory_inputs(config: dict, allowed, *, histology: bool) -> list[str]:
    validate_training_config(config, in_memory=True)
    slices = [str(value) for value in config["slices"]]
    if not slices:
        raise ValueError("Select at least one slice")
    if len(slices) != len(set(slices)):
        raise ValueError(f"Duplicate slice IDs: {slices}")
    unknown = [value for value in slices if value not in allowed]
    if unknown:
        raise ValueError(f"Unknown slice IDs: {unknown}")
    if config["mnn_enabled"] and len(slices) < 2:
        raise ValueError("MNN requires at least two selected slices")
    if int(config["knn"]) < 1 or int(config["hvg"]) < 1:
        raise ValueError("KNN and gene count must be positive")
    if histology:
        for key in ("uni_embedding_filename", "uni_barcode_filename"):
            if key not in config:
                raise KeyError(f"Missing histology input: {key}")
    else:
        if float(config["prior_mix_gamma"]) != 0.0:
            raise ValueError(
                "No aligned histology embedding is supplied; prior_mix_gamma must be 0"
            )
        if int(config["num_clusters"]) < 2:
            raise ValueError("num_clusters must be at least 2")
    return slices


def validate_dlpfc(config: dict) -> list[str]:
    return _validate_memory_inputs(config, ALL_DLPFC_SLICES, histology=True)


def preflight_dlpfc(config: dict) -> dict:
    slices = validate_dlpfc(config)
    root = Path(config["dataset_path"])
    rows = []
    for slice_id in slices:
        sample_root = root / slice_id
        paths = {
            "count": sample_root / "filtered_feature_bc_matrix.h5",
            "truth": sample_root / "truth.txt",
            "uni": sample_root / str(config["uni_embedding_filename"]),
            "uni_barcodes": sample_root / str(config["uni_barcode_filename"]),
        }
        missing = [str(path) for path in paths.values() if not path.is_file()]
        if missing:
            raise FileNotFoundError(missing)
        rows.append(
            {
                "slice": slice_id,
                **{f"{name}_path": str(path) for name, path in paths.items()},
            }
        )
    return {"dataset_path": str(root), "slices": slices, "files": rows}


def prepare_dlpfc(config: dict, *, progress=None) -> dict:
    slices = validate_dlpfc(config)
    root = Path(config["dataset_path"])
    random.seed(int(config["seed"]))
    np.random.seed(int(config["seed"]))
    started = time.time()

    adata_list = []
    for index, slice_id in enumerate(slices):
        if progress is not None:
            progress.update(index)
        sample_root = root / slice_id
        count_path = sample_root / "filtered_feature_bc_matrix.h5"
        truth_path = sample_root / "truth.txt"
        image_path = sample_root / str(config["uni_embedding_filename"])
        barcode_path = sample_root / str(config["uni_barcode_filename"])
        for required in (count_path, truth_path, image_path, barcode_path):
            if not required.is_file():
                raise FileNotFoundError(required)

        adata = sc.read_visium(
            str(sample_root),
            count_file="filtered_feature_bc_matrix.h5",
            load_images=False,
        )
        raw_spots = int(adata.n_obs)
        ensure_spatial_coordinates(adata, str(sample_root))
        adata.var_names_make_unique()
        truth = pd.read_csv(truth_path, sep="\t", header=None)[1]
        if len(truth) != adata.n_obs:
            raise ValueError(f"{slice_id}: truth rows {len(truth)} != spots {adata.n_obs}")
        adata.obs["ground_truth"] = truth.to_numpy()
        adata = adata[~pd.isnull(adata.obs["ground_truth"])].copy()
        load_image_embedding(adata, str(image_path), str(barcode_path))
        preprocess_hvg(adata, n_top_genes=int(config["hvg"]))
        adata_list.append(adata)
        logger.info(
            f"[{index + 1:02d}/{len(slices)}] loaded {slice_id}: raw={raw_spots:,}, labeled={adata.n_obs:,}"
        )

    shared_genes = select_shared_genes(adata_list)
    if not shared_genes:
        raise ValueError("No shared highly variable genes among selected slices")
    logger.info(f"Shared HVGs: {len(shared_genes):,}")

    feature_parts = []
    image_parts = []
    spatial_parts = []
    truth_parts = []
    barcode_parts = []
    slice_label_parts = []
    edge_parts = []
    sample_rows = []
    offset = 0
    for code, (slice_id, adata) in enumerate(zip(slices, adata_list)):
        if progress is not None:
            progress.update(len(slices) + code)
        features = np.asarray(generate_gene_expr(adata, shared_genes), dtype=np.float32)
        image = np.asarray(adata.obsm["image_feat"], dtype=np.float32)
        spatial_coordinates = np.asarray(adata.obsm["spatial"], dtype=np.float32)
        truth = adata.obs["ground_truth"].astype(str).to_numpy()
        local_barcodes = np.asarray(adata.obs_names.astype(str).to_numpy(), dtype=str)

        barcodes = np.char.add(local_barcodes, f"-{code}")
        local_edge = build_spatial_knn_graph(spatial_coordinates, int(config["knn"]))
        n = int(adata.n_obs)

        feature_parts.append(features)
        image_parts.append(image)
        spatial_parts.append(spatial_coordinates)
        truth_parts.append(truth)
        barcode_parts.append(barcodes)
        slice_label_parts.append(np.full(n, code, dtype=np.int64))
        edge_parts.append(local_edge + offset)
        sample_rows.append(
            {
                "sample": slice_id,
                "sample_index": code,
                "offset_start": offset,
                "offset_stop": offset + n,
                "selected_bins": n,
                "knn_k": int(config["knn"]),
                "symmetric_edges": int(local_edge.shape[1]),
                "mean_symmetric_degree": float(local_edge.shape[1] / n),
            }
        )
        offset += n
        logger.info(
            f"[{code + 1:02d}/{len(slices)}] graph {slice_id}: spots={n:,}, edges={local_edge.shape[1]:,}"
        )

    features = np.concatenate(feature_parts).astype(np.float32, copy=False)
    image = np.concatenate(image_parts).astype(np.float32, copy=False)
    spatial_coordinates = np.concatenate(spatial_parts).astype(np.float32, copy=False)
    ground_truth = np.concatenate(truth_parts).astype(str)
    barcodes = np.concatenate(barcode_parts).astype(str)
    slice_labels = np.concatenate(slice_label_parts).astype(np.int64, copy=False)
    edge_index = merge_edge_parts(edge_parts)

    if len(np.unique(barcodes)) != len(barcodes):
        raise ValueError("Merged barcodes are not unique")
    if image.shape != (features.shape[0], UNI2H_EMBEDDING_DIM):
        raise ValueError(f"Unexpected merged UNI2h shape: {image.shape}")
    if not np.isfinite(features).all() or not np.isfinite(image).all():
        raise ValueError("Prepared features contain NaN or Inf")

    reduced, edge_probability = gene_edge_probabilities(
        features,
        edge_index,
        int(config["pca_components"]),
        int(config["pca_random_state"]),
    )
    reduced = np.asarray(reduced, dtype=np.float32)
    edge_probability = np.asarray(edge_probability, dtype=np.float32)
    metadata = {
        "dataset": "DLPFC",
        "data_root": str(root),
        "slices": slices,
        "samples": sample_rows,
        "knn_k": int(config["knn"]),
        "requested_hvg_per_slice": int(config["hvg"]),
        "total_cells": int(features.shape[0]),
        "total_genes": int(features.shape[1]),
        "total_symmetric_edges": int(edge_index.shape[1]),
        "pca_components": int(reduced.shape[1]),
        "elapsed_seconds": time.time() - started,
    }
    data = {
        "features": features,
        "image_features": image,
        "features_pca": reduced,
        "edge_index": edge_index,
        "edge_probability": edge_probability,
        "slice_codes": slice_labels,
        "spatial": spatial_coordinates,
        "barcodes": barcodes,
        "genes": np.asarray(shared_genes, dtype=str),
        "ground_truth": ground_truth,
        "metadata": metadata,
    }
    del adata_list, feature_parts, image_parts, edge_parts
    gc.collect()
    return data


# BaristaSeq, Stereo-seq and STARmap
def _multitech_slice_path(root: Path, config: dict, slice_id: str) -> Path:
    filename = str(config["slice_files"][slice_id])
    path = root / filename
    if path.parent.resolve() != root.resolve():
        raise ValueError(f"slice_files must contain root-level filenames: {filename}")
    return path


def validate_multitech(config: dict) -> list[str]:
    required = {"dataset_name", "slice_files", "ground_truth_field"}
    missing = sorted(required.difference(config))
    if missing:
        raise KeyError(f"Missing multi-tech configuration keys: {missing}")
    return _validate_memory_inputs(config, config["slice_files"], histology=False)


def preflight_multitech(config: dict) -> dict:
    slices = validate_multitech(config)
    root = Path(config["dataset_path"])
    truth_field = str(config["ground_truth_field"])
    expression_layer = config.get("expression_layer")
    rows = []
    gene_orders: list[list[str]] = []
    truth_classes: set[str] = set()
    total_cells = 0
    for slice_id in slices:
        path = _multitech_slice_path(root, config, slice_id)
        if not path.is_file():
            raise FileNotFoundError(path)
        item = ad.read_h5ad(path, backed="r")
        if truth_field not in item.obs.columns:
            raise KeyError(f"{path.name}: missing obs[{truth_field!r}]")
        if "spatial" not in item.obsm or item.obsm["spatial"].shape != (item.n_obs, 2):
            raise ValueError(f"{path.name}: missing N-by-2 obsm['spatial']")
        if expression_layer is not None and expression_layer not in item.layers:
            raise KeyError(f"{path.name}: missing layers[{expression_layer!r}]")
        expression_genes = item.var_names
        if not item.obs_names.is_unique or not expression_genes.is_unique:
            raise ValueError(f"{path.name}: cell or expression-gene identifiers are not unique")
        missing_truth = int(item.obs[truth_field].isna().sum())
        if missing_truth:
            raise ValueError(f"{path.name}: {missing_truth} cells lack Ground Truth")
        current_truth = item.obs[truth_field].astype(str)
        if np.any(current_truth.to_numpy() == ""):
            raise ValueError(f"{path.name}: blank Ground Truth values")
        current_classes = sorted(current_truth.unique().tolist())
        truth_classes.update(current_classes)
        gene_orders.append(expression_genes.astype(str).tolist())
        rows.append(
            {
                "slice": slice_id,
                "file": path.name,
                "path": str(path),
                "cells": int(item.n_obs),
                "genes": int(len(expression_genes)),
                "ground_truth_classes": len(current_classes),
            }
        )
        total_cells += int(item.n_obs)
        if getattr(item, "file", None) is not None:
            item.file.close()

    shared_genes = list(gene_orders[0])
    for genes in gene_orders[1:]:
        present = set(genes)
        shared_genes = [gene for gene in shared_genes if gene in present]
    if not shared_genes:
        raise ValueError("No common genes across selected slices")
    expected_classes = int(config["num_clusters"])
    if len(truth_classes) != expected_classes:
        raise ValueError(
            f"Ground Truth union has {len(truth_classes)} classes, "
            f"but NUM_CLUSTERS={expected_classes}"
        )
    return {
        "dataset": str(config["dataset_name"]),
        "dataset_path": str(root),
        "slices": slices,
        "total_cells": total_cells,
        "common_genes": len(shared_genes),
        "ground_truth_classes": sorted(truth_classes),
        "files": rows,
    }


def _multitech_slim_source_item(
    path: Path, truth_field: str, expression_layer: str | None
) -> ad.AnnData:
    source = ad.read_h5ad(path)
    expression_genes = source.var_names
    matrix = source.X if expression_layer is None else source.layers[expression_layer]
    if not source.obs_names.is_unique or not expression_genes.is_unique:
        raise ValueError(f"{path.name}: duplicate cell or expression-gene names")
    matrix = matrix.copy()
    if sparse.issparse(matrix):
        matrix = matrix.tocsr()
        values = matrix.data
    else:
        matrix = np.asarray(matrix).copy()
        values = matrix.ravel()
    if values.size and (not np.isfinite(values).all() or np.min(values) < 0):
        raise ValueError(f"{path.name}: invalid expression values")
    row_sum = np.asarray(matrix.sum(axis=1)).ravel()
    keep = row_sum > 0
    removed = int((~keep).sum())
    if removed:
        logger.info(f"{path.name}: removing {removed} zero-expression cells")
    truth = source.obs[truth_field].astype(str).to_numpy()[keep]
    spatial = np.asarray(source.obsm["spatial"], dtype=np.float64)[keep]
    cell_ids = source.obs_names.astype(str)[keep]
    matrix = matrix[keep]
    obs = pd.DataFrame(
        {"Ground Truth": truth},
        index=pd.Index(cell_ids, name="cell_id"),
    )
    var = pd.DataFrame(index=pd.Index(expression_genes.astype(str), name="gene"))
    slim = ad.AnnData(X=matrix, obs=obs, var=var)
    slim.obsm["spatial"] = spatial
    slim.uns["raw_cells"] = int(len(keep))
    slim.uns["zero_expression_cells_removed"] = removed
    del source, matrix
    gc.collect()
    return slim


def _preprocess_panel_expression(item: ad.AnnData, requested_genes: int) -> None:
    sc.pp.normalize_total(item, target_sum=1e4)
    sc.pp.log1p(item)
    requested = min(int(requested_genes), int(item.n_vars))
    if requested == item.n_vars:
        item.var["highly_variable"] = True
    else:
        sc.pp.highly_variable_genes(
            item,
            flavor="seurat",
            n_top_genes=requested,
            inplace=True,
        )


def prepare_multitech(config: dict, *, progress=None) -> dict:
    slices = validate_multitech(config)
    root = Path(config["dataset_path"])
    truth_field = str(config["ground_truth_field"])
    expression_layer = config.get("expression_layer")
    random.seed(int(config["seed"]))
    np.random.seed(int(config["seed"]))
    started = time.time()

    items = []
    for index, slice_id in enumerate(slices):
        if progress is not None:
            progress.update(index)
        path = _multitech_slice_path(root, config, slice_id)
        item = _multitech_slim_source_item(path, truth_field, expression_layer)
        _preprocess_panel_expression(item, int(config["hvg"]))
        items.append(item)
        logger.info(
            f"[{index + 1:02d}/{len(slices)}] loaded {slice_id}: cells={item.n_obs:,}, genes={item.n_vars:,}"
        )

    shared_genes = select_shared_genes(items)
    if not shared_genes:
        raise ValueError("No shared selected genes among slices")
    logger.info(f"Shared selected genes: {len(shared_genes):,}")

    feature_parts, spatial_parts, truth_parts, barcode_parts = [], [], [], []
    slice_code_parts, edge_parts, sample_rows = [], [], []
    offset = 0
    for code, (slice_id, item) in enumerate(zip(slices, items)):
        if progress is not None:
            progress.update(len(slices) + code)
        features = np.asarray(generate_gene_expr(item, shared_genes), dtype=np.float32)
        spatial = np.asarray(item.obsm["spatial"], dtype=np.float32)
        truth = item.obs["Ground Truth"].astype(str).to_numpy()
        original = np.asarray(item.obs_names.astype(str).to_numpy(), dtype=str)
        barcodes = np.char.add(f"{slice_id}::", original)
        local_edge = build_spatial_knn_graph(spatial, int(config["knn"]))
        n = int(item.n_obs)
        feature_parts.append(features)
        spatial_parts.append(spatial)
        truth_parts.append(truth)
        barcode_parts.append(barcodes)
        slice_code_parts.append(np.full(n, code, dtype=np.int64))
        edge_parts.append(local_edge + offset)
        sample_rows.append(
            {
                "sample": slice_id,
                "sample_index": code,
                "source_path": str(_multitech_slice_path(root, config, slice_id)),
                "raw_cells": int(item.uns["raw_cells"]),
                "zero_expression_cells_removed": int(item.uns["zero_expression_cells_removed"]),
                "offset_start": offset,
                "offset_stop": offset + n,
                "selected_cells": n,
                "knn_k": int(config["knn"]),
                "symmetric_edges": int(local_edge.shape[1]),
                "mean_symmetric_degree": float(local_edge.shape[1] / n),
            }
        )
        offset += n
        logger.info(
            f"[{code + 1:02d}/{len(slices)}] graph {slice_id}: cells={n:,}, edges={local_edge.shape[1]:,}"
        )

    features = np.concatenate(feature_parts).astype(np.float32, copy=False)
    spatial = np.concatenate(spatial_parts).astype(np.float32, copy=False)
    ground_truth = np.concatenate(truth_parts).astype(str)
    barcodes = np.concatenate(barcode_parts).astype(str)
    slice_codes = np.concatenate(slice_code_parts).astype(np.int64, copy=False)
    edge_index = merge_edge_parts(edge_parts)

    if len(np.unique(barcodes)) != len(barcodes):
        raise ValueError("Slice-prefixed cell IDs are not unique")
    if not np.isfinite(features).all() or not np.isfinite(spatial).all():
        raise ValueError("Features or spatial coordinates contain NaN/Inf")
    reduced, edge_probability = gene_edge_probabilities(
        features,
        edge_index,
        int(config["pca_components"]),
        int(config["pca_random_state"]),
    )
    reduced = np.asarray(reduced, dtype=np.float32)
    edge_probability = np.asarray(edge_probability, dtype=np.float32)
    metadata = {
        "dataset": str(config["dataset_name"]),
        "data_root": str(root),
        "slices": slices,
        "samples": sample_rows,
        "knn_k": int(config["knn"]),
        "requested_genes_per_slice": int(config["hvg"]),
        "expression_layer": expression_layer or "X",
        "total_cells": int(features.shape[0]),
        "zero_expression_cells_removed": int(
            sum(row["zero_expression_cells_removed"] for row in sample_rows)
        ),
        "total_genes": int(features.shape[1]),
        "total_symmetric_edges": int(edge_index.shape[1]),
        "pca_components": int(reduced.shape[1]),
        "ground_truth_classes": sorted(np.unique(ground_truth).tolist()),
        "elapsed_seconds": time.time() - started,
    }
    data = {
        "features": features,
        "features_pca": reduced,
        "edge_index": edge_index,
        "edge_probability": edge_probability,
        "slice_codes": slice_codes,
        "spatial": spatial,
        "barcodes": barcodes,
        "genes": np.asarray(shared_genes, dtype=str),
        "ground_truth": ground_truth,
        "metadata": metadata,
    }
    del items, feature_parts, spatial_parts, edge_parts
    gc.collect()
    return data


# MERFISH (Moffitt et al., 2018)
ALL_MERFISH_SLICES = ["-0.04", "-0.09", "-0.14", "-0.19", "-0.24"]


def _merfish_slice_path(root: Path, slice_id: str) -> Path:
    value = str(slice_id)
    if value not in ALL_MERFISH_SLICES:
        raise ValueError(f"Unknown MERFISH Animal1 slice: {value}")
    return root / f"MERFISH_{value.lstrip('-')}.h5ad"


def validate_merfish(config: dict) -> list[str]:
    return _validate_memory_inputs(config, ALL_MERFISH_SLICES, histology=False)


def preflight_merfish(config: dict) -> dict:
    slices = validate_merfish(config)
    root = Path(config["dataset_path"])
    rows = []
    total_cells = 0
    gene_order = None
    for slice_id in slices:
        path = _merfish_slice_path(root, slice_id)
        if not path.is_file():
            raise FileNotFoundError(path)
        item = ad.read_h5ad(path, backed="r")
        required_obs = {"slice", "Ground Truth"}
        if not required_obs.issubset(item.obs.columns):
            raise KeyError(
                f"{path.name}: missing obs fields {required_obs - set(item.obs.columns)}"
            )
        if "spatial" not in item.obsm or item.obsm["spatial"].shape != (item.n_obs, 2):
            raise ValueError(f"{path.name}: missing N-by-2 obsm['spatial']")
        genes = np.asarray(item.var_names.astype(str))
        if gene_order is None:
            gene_order = genes
        elif not np.array_equal(gene_order, genes):
            raise ValueError(f"{path.name}: gene order differs across slices")
        missing_truth = int(item.obs["Ground Truth"].isna().sum())
        if missing_truth:
            raise ValueError(f"{path.name}: {missing_truth} cells lack Ground Truth")
        rows.append(
            {
                "slice": slice_id,
                "path": str(path),
                "cells": int(item.n_obs),
                "genes": int(item.n_vars),
                "ground_truth_classes": int(item.obs["Ground Truth"].nunique()),
            }
        )
        total_cells += int(item.n_obs)
        if getattr(item, "file", None) is not None:
            item.file.close()
    return {
        "dataset_path": str(root),
        "slices": slices,
        "total_cells": total_cells,
        "measured_genes": int(len(gene_order)),
        "files": rows,
    }


def prepare_merfish(config: dict, *, progress=None) -> dict:
    slices = validate_merfish(config)
    root = Path(config["dataset_path"])
    random.seed(int(config["seed"]))
    np.random.seed(int(config["seed"]))
    started = time.time()

    items = []
    for index, slice_id in enumerate(slices):
        if progress is not None:
            progress.update(index)
        path = _merfish_slice_path(root, slice_id)
        item = ad.read_h5ad(path)
        item.var_names_make_unique()
        if "spatial" not in item.obsm:
            raise KeyError(f"{path.name}: obsm['spatial'] is absent")
        truth = item.obs["Ground Truth"]
        if truth.isna().any():
            raise ValueError(f"{path.name}: Ground Truth contains missing values")
        observed_slice = set(item.obs["slice"].astype(str))
        if observed_slice != {slice_id}:
            raise ValueError(f"{path.name}: obs['slice']={observed_slice}, expected {slice_id}")
        _preprocess_panel_expression(item, int(config["hvg"]))
        items.append(item)
        logger.info(
            f"[{index + 1:02d}/{len(slices)}] loaded {slice_id}: cells={item.n_obs:,}, genes={item.n_vars:,}"
        )

    shared_genes = select_shared_genes(items)
    if not shared_genes:
        raise ValueError("No shared selected genes among MERFISH slices")
    logger.info(f"Shared selected genes: {len(shared_genes):,}")

    feature_parts, spatial_parts, truth_parts, barcode_parts = [], [], [], []
    slice_code_parts, edge_parts, sample_rows = [], [], []
    offset = 0
    for code, (slice_id, item) in enumerate(zip(slices, items)):
        if progress is not None:
            progress.update(len(slices) + code)
        features = np.asarray(generate_gene_expr(item, shared_genes), dtype=np.float32)
        spatial = np.asarray(item.obsm["spatial"], dtype=np.float32)
        truth = item.obs["Ground Truth"].astype(str).to_numpy()
        original = np.asarray(item.obs_names.astype(str).to_numpy(), dtype=str)
        barcodes = np.char.add(f"{slice_id}::", original)
        local_edge = build_spatial_knn_graph(spatial, int(config["knn"]))
        n = int(item.n_obs)
        feature_parts.append(features)
        spatial_parts.append(spatial)
        truth_parts.append(truth)
        barcode_parts.append(barcodes)
        slice_code_parts.append(np.full(n, code, dtype=np.int64))
        edge_parts.append(local_edge + offset)
        sample_rows.append(
            {
                "sample": slice_id,
                "sample_index": code,
                "source_path": str(_merfish_slice_path(root, slice_id)),
                "offset_start": offset,
                "offset_stop": offset + n,
                "selected_cells": n,
                "knn_k": int(config["knn"]),
                "symmetric_edges": int(local_edge.shape[1]),
                "mean_symmetric_degree": float(local_edge.shape[1] / n),
            }
        )
        offset += n
        logger.info(
            f"[{code + 1:02d}/{len(slices)}] graph {slice_id}: cells={n:,}, edges={local_edge.shape[1]:,}"
        )

    features = np.concatenate(feature_parts).astype(np.float32, copy=False)
    spatial = np.concatenate(spatial_parts).astype(np.float32, copy=False)
    ground_truth = np.concatenate(truth_parts).astype(str)
    barcodes = np.concatenate(barcode_parts).astype(str)
    slice_codes = np.concatenate(slice_code_parts).astype(np.int64, copy=False)
    edge_index = merge_edge_parts(edge_parts)

    if len(np.unique(barcodes)) != len(barcodes):
        raise ValueError("Prefixed MERFISH cell IDs are not unique")
    if not np.isfinite(features).all() or not np.isfinite(spatial).all():
        raise ValueError("MERFISH features or spatial coordinates contain NaN/Inf")
    reduced, edge_probability = gene_edge_probabilities(
        features, edge_index, int(config["pca_components"]), int(config["pca_random_state"])
    )
    reduced = np.asarray(reduced, dtype=np.float32)
    edge_probability = np.asarray(edge_probability, dtype=np.float32)
    metadata = {
        "dataset": "MERFISH mouse hypothalamus (Animal 1)",
        "data_root": str(root),
        "slices": slices,
        "samples": sample_rows,
        "knn_k": int(config["knn"]),
        "requested_genes": int(config["hvg"]),
        "total_cells": int(features.shape[0]),
        "total_genes": int(features.shape[1]),
        "total_symmetric_edges": int(edge_index.shape[1]),
        "pca_components": int(reduced.shape[1]),
        "ground_truth_classes": sorted(np.unique(ground_truth).tolist()),
        "elapsed_seconds": time.time() - started,
    }
    data = {
        "features": features,
        "features_pca": reduced,
        "edge_index": edge_index,
        "edge_probability": edge_probability,
        "slice_codes": slice_codes,
        "spatial": spatial,
        "barcodes": barcodes,
        "genes": np.asarray(shared_genes, dtype=str),
        "ground_truth": ground_truth,
        "metadata": metadata,
    }
    del items, feature_parts, spatial_parts, edge_parts
    gc.collect()
    return data


# Visium mouse brain
ALL_MOUSEBRAIN_SLICES = ["anterior", "posterior", "coronal"]


COUNT_FILES = {
    "anterior": "V1_Mouse_Brain_Sagittal_Anterior_filtered_feature_bc_matrix.h5",
    "posterior": "V1_Mouse_Brain_Sagittal_Posterior_filtered_feature_bc_matrix.h5",
    "coronal": "V1_Adult_Mouse_Brain_filtered_feature_bc_matrix.h5",
}


def validate_mousebrain(config: dict) -> list[str]:
    slices = _validate_memory_inputs(config, ALL_MOUSEBRAIN_SLICES, histology=True)
    if int(config["num_clusters"]) < 2:
        raise ValueError("Mclust num_clusters must be at least two")
    min_gap = float(config.get("mnn_negative_min_gap_fraction", 0.20))
    max_gap = float(config.get("mnn_negative_max_gap_fraction", 1.00))
    if min_gap < 0 or max_gap <= min_gap:
        raise ValueError("MNN negative gap fractions require 0 <= min_gap < max_gap")

    return slices


def preflight_mousebrain(config: dict) -> dict:
    slices = validate_mousebrain(config)
    root = Path(config["dataset_path"])
    rows = []
    for slice_id in slices:
        sample_root = root / slice_id
        paths = {
            "count": sample_root / COUNT_FILES[slice_id],
            "positions": sample_root / "spatial" / "tissue_positions_list.csv",
            "uni": sample_root / str(config["uni_embedding_filename"]),
            "uni_barcodes": sample_root / str(config["uni_barcode_filename"]),
        }
        missing = [str(path) for path in paths.values() if not path.is_file()]
        if missing:
            raise FileNotFoundError(missing)
        rows.append(
            {
                "slice": slice_id,
                **{f"{name}_path": str(path) for name, path in paths.items()},
            }
        )
    return {"dataset_path": str(root), "slices": slices, "files": rows}


def prepare_mousebrain(config: dict, *, progress=None) -> dict:
    slices = validate_mousebrain(config)
    root = Path(config["dataset_path"])
    random.seed(int(config["seed"]))
    np.random.seed(int(config["seed"]))
    started = time.time()

    adata_list = []
    for index, slice_id in enumerate(slices):
        if progress is not None:
            progress.update(index)
        sample_root = root / slice_id
        count_filename = COUNT_FILES[slice_id]
        count_path = sample_root / count_filename
        image_path = sample_root / str(config["uni_embedding_filename"])
        barcode_path = sample_root / str(config["uni_barcode_filename"])
        for required in (count_path, image_path, barcode_path):
            if not required.is_file():
                raise FileNotFoundError(required)

        adata = sc.read_visium(str(sample_root), count_file=count_filename, load_images=False)
        ensure_spatial_coordinates(adata, str(sample_root))
        adata.var_names_make_unique()
        load_image_embedding(adata, str(image_path), str(barcode_path))
        preprocess_hvg(adata, n_top_genes=int(config["hvg"]))
        adata_list.append(adata)
        logger.info(f"[{index + 1:02d}/{len(slices)}] loaded {slice_id}: spots={adata.n_obs:,}")

    shared_genes = select_shared_genes(adata_list)
    if not shared_genes:
        raise ValueError("No shared highly variable genes among selected slices")
    logger.info(f"Shared HVGs: {len(shared_genes):,}")

    feature_parts = []
    image_parts = []
    spatial_parts = []
    barcode_parts = []
    slice_label_parts = []
    edge_parts = []
    sample_rows = []
    offset = 0
    for code, (slice_id, adata_item) in enumerate(zip(slices, adata_list)):
        if progress is not None:
            progress.update(len(slices) + code)
        features = np.asarray(generate_gene_expr(adata_item, shared_genes), dtype=np.float32)
        image = np.asarray(adata_item.obsm["image_feat"], dtype=np.float32)
        spatial_coordinates = np.asarray(adata_item.obsm["spatial"], dtype=np.float32)
        local_barcodes = np.asarray(adata_item.obs_names.astype(str).to_numpy(), dtype=str)
        barcodes = np.char.add(local_barcodes, f"-{code}")
        local_edge = build_spatial_knn_graph(spatial_coordinates, int(config["knn"]))
        n = int(adata_item.n_obs)

        feature_parts.append(features)
        image_parts.append(image)
        spatial_parts.append(spatial_coordinates)
        barcode_parts.append(barcodes)
        slice_label_parts.append(np.full(n, code, dtype=np.int64))
        edge_parts.append(local_edge + offset)
        sample_rows.append(
            {
                "sample": slice_id,
                "sample_index": code,
                "count_filename": COUNT_FILES[slice_id],
                "offset_start": offset,
                "offset_stop": offset + n,
                "selected_bins": n,
                "knn_k": int(config["knn"]),
                "symmetric_edges": int(local_edge.shape[1]),
                "mean_symmetric_degree": float(local_edge.shape[1] / n),
            }
        )
        offset += n
        logger.info(
            f"[{code + 1:02d}/{len(slices)}] graph {slice_id}: spots={n:,}, edges={local_edge.shape[1]:,}"
        )

    features = np.concatenate(feature_parts).astype(np.float32, copy=False)
    image = np.concatenate(image_parts).astype(np.float32, copy=False)
    spatial_coordinates = np.concatenate(spatial_parts).astype(np.float32, copy=False)
    barcodes = np.concatenate(barcode_parts).astype(str)
    slice_labels = np.concatenate(slice_label_parts).astype(np.int64, copy=False)
    edge_index = merge_edge_parts(edge_parts)

    if len(np.unique(barcodes)) != len(barcodes):
        raise ValueError("Merged barcodes are not unique")
    if image.shape != (features.shape[0], UNI2H_EMBEDDING_DIM):
        raise ValueError(f"Unexpected merged UNI2h shape: {image.shape}")
    if not np.isfinite(features).all() or not np.isfinite(image).all():
        raise ValueError("Prepared features contain NaN or Inf")

    reduced, edge_probability = gene_edge_probabilities(
        features,
        edge_index,
        int(config["pca_components"]),
        int(config["pca_random_state"]),
    )
    reduced = np.asarray(reduced, dtype=np.float32)
    edge_probability = np.asarray(edge_probability, dtype=np.float32)
    metadata = {
        "dataset": "Visium mouse brain",
        "data_root": str(root),
        "slices": slices,
        "samples": sample_rows,
        "knn_k": int(config["knn"]),
        "requested_hvg_per_slice": int(config["hvg"]),
        "total_cells": int(features.shape[0]),
        "total_genes": int(features.shape[1]),
        "total_symmetric_edges": int(edge_index.shape[1]),
        "pca_components": int(reduced.shape[1]),
        "elapsed_seconds": time.time() - started,
    }
    data = {
        "features": features,
        "image_features": image,
        "features_pca": reduced,
        "edge_index": edge_index,
        "edge_probability": edge_probability,
        "slice_codes": slice_labels,
        "spatial": spatial_coordinates,
        "barcodes": barcodes,
        "genes": np.asarray(shared_genes, dtype=str),
        "metadata": metadata,
    }
    del adata_list, feature_parts, image_parts, edge_parts
    gc.collect()
    return data


# MOSTA (Chen et al., 2022)
FIVE_STAGE_SLICES = [
    "E14.5_E1S1",
    "E13.5_E1S3",
    "E12.5_E1S1",
    "E11.5_E1S1",
    "E10.5_E2S1",
]


EXPECTED_CELLS_BY_SLICE = {
    "E14.5_E1S1": 102517,
    "E13.5_E1S3": 84615,
    "E12.5_E1S1": 51321,
    "E11.5_E1S1": 30080,
    "E10.5_E2S1": 8494,
}


EXPECTED_TOTAL_CELLS = 277027
EXPECTED_TRUTH_CATEGORIES = 40


MISSING_TRUTH_TOKENS = {
    "",
    "nan",
    "na",
    "none",
    "null",
    "unknown",
    "unassigned",
    "unlabeled",
}


def _embryo_selected_layout(config: dict) -> dict:
    """Map consecutive developmental stages onto the cached rows."""
    prepared = Path(config["prepared_path"])
    metadata = read_preparation_metadata(prepared)
    configured = list(map(str, config["slices"]))
    if configured != FIVE_STAGE_SLICES:
        raise ValueError(
            {
                "required_five_stage_order": FIVE_STAGE_SLICES,
                "configured_slices": configured,
            }
        )

    rows_by_name = {str(row["sample"]): row for row in metadata["samples"]}
    missing = [name for name in configured if name not in rows_by_name]
    if missing:
        raise KeyError(f"Prepared metadata lacks selected slices: {missing}")
    selected_global_codes = np.asarray(
        [int(rows_by_name[name]["sample_index"]) for name in configured],
        dtype=np.int64,
    )

    full_codes = np.load(prepared / "slice_labels.npy", mmap_mode="r")
    keep = np.isin(full_codes, selected_global_codes)
    selected_indices = np.flatnonzero(keep).astype(np.int64, copy=False)
    if selected_indices.size != EXPECTED_TOTAL_CELLS:
        raise RuntimeError(
            f"Expected {EXPECTED_TOTAL_CELLS} selected cells, got {selected_indices.size}"
        )
    if not np.array_equal(
        selected_indices,
        np.arange(selected_indices[0], selected_indices[-1] + 1, dtype=np.int64),
    ):
        raise RuntimeError("The selected five stages are not contiguous in the prepared cache")
    row_slice = slice(int(selected_indices[0]), int(selected_indices[-1]) + 1)

    code_map = np.full(int(np.max(full_codes)) + 1, -1, dtype=np.int64)
    code_map[selected_global_codes] = np.arange(len(configured), dtype=np.int64)
    local_codes = code_map[np.asarray(full_codes[row_slice], dtype=np.int64)]
    if not np.array_equal(np.unique(local_codes), np.arange(len(configured))):
        raise RuntimeError("Selected slice codes are not consecutive after remapping")

    selected_metadata = deepcopy(metadata)
    selected_rows = []
    offset = 0
    cells_by_slice = {}
    for local_code, name in enumerate(configured):
        source_row = deepcopy(rows_by_name[name])
        count = int(np.sum(local_codes == local_code))
        expected_count = EXPECTED_CELLS_BY_SLICE[name]
        if count != expected_count:
            raise RuntimeError(f"{name}: expected {expected_count} cells, got {count}")
        source_row["source_sample_index"] = int(source_row["sample_index"])
        source_row["sample_index"] = local_code
        source_row["offset_start"] = offset
        source_row["offset_stop"] = offset + count
        selected_rows.append(source_row)
        cells_by_slice[name] = count
        offset += count
    selected_metadata["samples"] = selected_rows
    selected_metadata["num_slices"] = len(configured)
    selected_metadata["total_cells"] = int(offset)
    selected_metadata["subset_slices"] = configured

    return {
        "prepared": prepared,
        "metadata": selected_metadata,
        "full_metadata": metadata,
        "full_codes": full_codes,
        "keep": keep,
        "indices": selected_indices,
        "row_slice": row_slice,
        "local_codes": local_codes,
        "selected_global_codes": selected_global_codes,
        "cells_by_slice": cells_by_slice,
    }


def load_embryo_truth(config: dict, layout: dict | None = None) -> np.ndarray:
    """Align annotations with the selected stages."""
    if layout is None:
        layout = _embryo_selected_layout(config)
    truth_path = layout["prepared"] / "ground_truth.npy"
    if not truth_path.is_file():
        raise FileNotFoundError(truth_path)
    truth = np.asarray(
        np.load(truth_path, mmap_mode="r")[layout["row_slice"]],
        dtype=str,
    )
    truth = np.char.strip(truth)
    missing = np.asarray([str(value).strip().lower() in MISSING_TRUTH_TOKENS for value in truth])
    if missing.any():
        raise ValueError(f"Selected ground truth contains {int(missing.sum())} missing labels")
    return truth


def validate_embryo(config: dict) -> None:
    validate_training_config(config)
    if list(map(str, config["slices"])) != FIVE_STAGE_SLICES:
        raise ValueError("This adapter requires E14.5 through E10.5 in that order")
    expected_pairs = [(0, 1), (1, 2), (2, 3), (3, 4)]
    actual_pairs = [tuple(map(int, pair)) for pair in config["mnn_slice_pairs"]]
    if actual_pairs != expected_pairs:
        raise ValueError("The five-stage run requires four adjacent-stage MNN pairs")
    if float(config["prior_mix_gamma"]) != 0.0:
        raise ValueError("The MOSTA embryo data have no histology; set prior_mix_gamma to 0")
    if int(config.get("knn", -1)) != 8:
        raise ValueError("The MOSTA cache is built with knn: 8")
    if int(config["num_clusters"]) != EXPECTED_TRUTH_CATEGORIES:
        raise ValueError(
            f"The selected annotation union requires {EXPECTED_TRUTH_CATEGORIES} clusters"
        )
    min_gap = float(config.get("mnn_negative_min_gap_fraction", 0.20))
    max_gap = float(config.get("mnn_negative_max_gap_fraction", 1.00))
    if min_gap < 0 or max_gap <= min_gap:
        raise ValueError("Require 0 <= min_gap < max_gap")


def preflight_embryo(config: dict) -> dict:
    validate_embryo(config)
    layout = _embryo_selected_layout(config)
    prepared = layout["prepared"]
    required = [
        "features_log1p.npy",
        "edge_index.npy",
        "edge_drop_probability.npy",
        "slice_labels.npy",
        "spatial.npy",
        "barcodes_prefixed.npy",
        "gene_names.npy",
        "ground_truth.npy",
    ]
    missing = [name for name in required if not (prepared / name).is_file()]
    if missing:
        raise FileNotFoundError(missing)

    features = np.load(prepared / "features_log1p.npy", mmap_mode="r")
    edge = np.load(prepared / "edge_index.npy", mmap_mode="r")
    probabilities = np.load(prepared / "edge_drop_probability.npy", mmap_mode="r")
    if features.shape[0] != layout["full_codes"].size:
        raise ValueError("Feature rows do not match full slice labels")
    if edge.shape[0] != 2 or probabilities.shape != (edge.shape[1],):
        raise ValueError("Prepared edge arrays are inconsistent")
    edge_keep = layout["keep"][edge[0]] & layout["keep"][edge[1]]

    truth = load_embryo_truth(config, layout)
    truth_categories, truth_counts = np.unique(truth, return_counts=True)
    if truth_categories.size != EXPECTED_TRUTH_CATEGORIES:
        raise RuntimeError(
            f"Expected {EXPECTED_TRUTH_CATEGORIES} truth categories, got {truth_categories.size}"
        )
    per_slice_truth_categories = {}
    for code, name in enumerate(config["slices"]):
        per_slice_truth_categories[str(name)] = int(
            np.unique(truth[layout["local_codes"] == code]).size
        )

    return {
        "prepared_path": str(prepared),
        "slices": list(config["slices"]),
        "cells": int(layout["indices"].size),
        "cells_by_slice": dict(layout["cells_by_slice"]),
        "genes": int(features.shape[1]),
        "edges": int(edge_keep.sum()),
        "knn_k": int(layout["full_metadata"]["knn_k"]),
        "ground_truth_categories": int(truth_categories.size),
        "ground_truth_categories_by_slice": per_slice_truth_categories,
        "truth_category_counts": {
            str(name): int(count) for name, count in zip(truth_categories, truth_counts)
        },
    }


def load_embryo_arrays(config: dict) -> dict:
    layout = _embryo_selected_layout(config)
    prepared = layout["prepared"]
    row_slice = layout["row_slice"]
    full_edge = np.load(prepared / "edge_index.npy", mmap_mode="r")
    edge_keep = layout["keep"][full_edge[0]] & layout["keep"][full_edge[1]]
    node_map = np.full(layout["full_codes"].size, -1, dtype=np.int64)
    node_map[layout["indices"]] = np.arange(layout["indices"].size, dtype=np.int64)
    selected_edge = node_map[np.asarray(full_edge[:, edge_keep], dtype=np.int64)]

    arrays = {
        "features": np.asarray(
            np.load(prepared / "features_log1p.npy", mmap_mode="r")[row_slice],
            dtype=np.float32,
        ),
        "edge_index": np.asarray(selected_edge, dtype=np.int64),
        "edge_probability": np.asarray(
            np.load(prepared / "edge_drop_probability.npy", mmap_mode="r")[edge_keep],
            dtype=np.float32,
        ),
        "slice_codes": np.asarray(layout["local_codes"], dtype=np.int64),
        "spatial": np.asarray(
            np.load(prepared / "spatial.npy", mmap_mode="r")[row_slice],
            dtype=np.float32,
        ),
        "barcodes": np.asarray(
            np.load(prepared / "barcodes_prefixed.npy", allow_pickle=True)[row_slice]
        ),
        "genes": np.asarray(np.load(prepared / "gene_names.npy", allow_pickle=True)),
        "metadata": layout["metadata"],
        "ground_truth": load_embryo_truth(config, layout),
    }
    n = arrays["features"].shape[0]
    e = arrays["edge_index"].shape[1]
    if n != EXPECTED_TOTAL_CELLS:
        raise RuntimeError(f"Selected feature rows changed: {n}")
    if arrays["features"].dtype != np.float32:
        raise TypeError("features must be float32")
    if arrays["edge_index"].dtype != np.int64:
        raise TypeError("edge_index must be int64")
    if arrays["edge_probability"].shape != (e,):
        raise ValueError("edge probability count does not match selected edge_index")
    if arrays["slice_codes"].shape != (n,) or arrays["spatial"].shape != (n, 2):
        raise ValueError("Selected cell-level arrays have inconsistent shapes")
    if len(np.unique(arrays["barcodes"].astype(str))) != n:
        raise ValueError("Selected prefixed barcodes are not unique")
    if not np.isfinite(arrays["features"]).all():
        raise ValueError("Selected expression features contain NaN/Inf")
    if not np.isfinite(arrays["edge_probability"]).all():
        raise ValueError("Selected edge probabilities contain NaN/Inf")
    if arrays["edge_index"].min() < 0 or arrays["edge_index"].max() >= n:
        raise ValueError("Selected edge_index contains an out-of-range node")
    if np.any(
        arrays["slice_codes"][arrays["edge_index"][0]]
        != arrays["slice_codes"][arrays["edge_index"][1]]
    ):
        raise ValueError("A selected spatial graph edge crosses slices")
    return arrays


# Xenium and Visium HD
def preflight_prepared(config: dict) -> dict:
    validate_training_config(config)
    prepared = Path(config["prepared_path"])
    metadata = read_preparation_metadata(prepared)
    actual = [str(row["sample"]) for row in metadata["samples"]]
    expected = list(map(str, config["slices"]))
    if actual != expected:
        raise ValueError({"prepared_slices": actual, "configured_slices": expected})
    required_files = [
        "features_log1p.npy",
        "edge_index.npy",
        "edge_drop_probability.npy",
        "slice_labels.npy",
        "spatial.npy",
        "barcodes_prefixed.npy",
        "gene_names.npy",
    ]
    missing = [name for name in required_files if not (prepared / name).exists()]
    if missing:
        raise FileNotFoundError(missing)
    features = np.load(prepared / "features_log1p.npy", mmap_mode="r")
    edge = np.load(prepared / "edge_index.npy", mmap_mode="r")
    labels = np.load(prepared / "slice_labels.npy", mmap_mode="r")
    if features.shape[0] != labels.size or edge.shape[0] != 2:
        raise ValueError("Prepared array shapes are inconsistent")
    return {
        "prepared_path": str(prepared),
        "slices": actual,
        "cells": int(features.shape[0]),
        "genes": int(features.shape[1]),
        "edges": int(edge.shape[1]),
        "knn_k": int(metadata["knn_k"]),
    }


def load_prepared_arrays(config: dict) -> dict:
    prepared = Path(config["prepared_path"])
    metadata = read_preparation_metadata(prepared)
    arrays = {
        "features": np.asarray(
            np.load(prepared / "features_log1p.npy", mmap_mode="r"), dtype=np.float32
        ),
        "edge_index": np.asarray(
            np.load(prepared / "edge_index.npy", mmap_mode="r"), dtype=np.int64
        ),
        "edge_probability": np.asarray(
            np.load(prepared / "edge_drop_probability.npy", mmap_mode="r"), dtype=np.float32
        ),
        "slice_codes": np.asarray(
            np.load(prepared / "slice_labels.npy", mmap_mode="r"), dtype=np.int64
        ),
        "spatial": np.asarray(np.load(prepared / "spatial.npy", mmap_mode="r"), dtype=np.float32),
        "barcodes": np.asarray(np.load(prepared / "barcodes_prefixed.npy", allow_pickle=True)),
        "genes": np.asarray(np.load(prepared / "gene_names.npy", allow_pickle=True)),
        "metadata": metadata,
    }
    n = arrays["features"].shape[0]
    e = arrays["edge_index"].shape[1]
    if arrays["features"].dtype != np.float32 or arrays["edge_index"].dtype != np.int64:
        raise TypeError("features must be float32 and edge_index int64")
    if arrays["edge_probability"].shape != (e,):
        raise ValueError("edge probability count does not match edge_index")
    if arrays["slice_codes"].shape != (n,) or arrays["spatial"].shape != (n, 2):
        raise ValueError("cell-level prepared arrays have inconsistent shapes")
    if (
        not np.isfinite(arrays["features"]).all()
        or not np.isfinite(arrays["edge_probability"]).all()
    ):
        raise ValueError("prepared inputs contain NaN/Inf")
    if arrays["edge_index"].min() < 0 or arrays["edge_index"].max() >= n:
        raise ValueError("edge_index contains an out-of-range cell index")
    return arrays


# Shared cache preparation
DISK_RECIPES = {"embryo", "xenium", "visium_hd"}


def needs_preparation(config: dict) -> bool:
    target = Path(config["prepared_path"])
    if (target / "preparation_metadata.json").is_file():
        return False
    if target.exists() and (not target.is_dir() or any(target.iterdir())):
        raise FileExistsError(f"Incomplete cache at {target}. Choose an empty prepared_path.")
    return True


def check_raw(adapter: str, config: dict) -> dict:
    root = Path(config["data_root"])
    if adapter == "embryo":
        validate_embryo(config)
        paths = [root / name for name in SLICE_FILES]
    else:
        validate_training_config(config)
        if adapter == "xenium":
            paths = [
                root / sample / name
                for sample in config["slices"]
                for name in ("cell_feature_matrix.h5", "cells.csv.gz")
            ]
        elif adapter == "visium_hd":
            paths = [
                sample[key]
                for sample in samples(config)
                for key in ("matrix", "image", "image_barcodes", "spatial_npy")
            ]
        else:
            raise ValueError(f"Unknown preparation recipe {adapter}")
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing raw input files: {missing}")
    return {
        "preparation_required": True,
        "data_root": str(root),
        "prepared_path": str(config["prepared_path"]),
        "raw_files_verified": len(paths),
        "slices": config["slices"],
    }


def ensure_prepared(adapter: str, config: dict, validate, *, progress=None) -> None:
    """Build and validate a cache before publishing it under the file lock."""
    if not needs_preparation(config):
        return
    import fcntl

    check_raw(adapter, config)
    target = Path(config["prepared_path"]).resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    with (target.parent / f".{target.name}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not needs_preparation(config):
            return
        logger.info("Preparing %s in %s", adapter, target)
        with TemporaryDirectory(dir=target.parent, prefix=f".{target.name}.") as tmp:
            inputs = {
                key: config[key]
                for key in (
                    "slices",
                    "uni_embedding_filename",
                    "uni_barcode_filename",
                    "hvg",
                    "knn",
                )
                if key in config
            }
            inputs["data_root"] = str(Path(config["data_root"]).resolve())
            inputs["prepared_path"] = str(target)
            with subprocess.Popen(
                [sys.executable, "-B", str(Path(__file__).resolve())],
                cwd=Path(__file__).resolve().parent,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
            ) as worker:
                tail = ""
                try:
                    worker.stdin.write(json.dumps([adapter, inputs, tmp]))
                    worker.stdin.close()
                    for line in worker.stdout:
                        if line.startswith("@step "):
                            if progress is not None:
                                progress.update(int(line.split()[1]))
                        else:
                            tail = (tail + line)[-4000:]
                except BaseException:
                    worker.kill()
                    raise
            if worker.returncode:
                raise RuntimeError(f"Preparation failed for {adapter}:\n{tail}")
            validate(dict(config, prepared_path=tmp))
            Path(tmp).rename(target)


def stage(done: int) -> None:
    """Send a completed preprocessing step to the parent process."""
    print(f"@step {done}", flush=True)


def normalize_log1p(x: sparse.spmatrix) -> sparse.csr_matrix:
    x = x.tocsr().astype(np.float32)
    totals = np.asarray(x.sum(axis=1)).ravel().astype(np.float32)
    if np.any(totals <= 0):
        bad = int(np.sum(totals <= 0))
        raise ValueError(f"Found {bad} zero-count filtered bins")
    x = sparse.diags(np.float32(1.0e4) / totals) @ x
    x = x.tocsr()
    x.data = np.log1p(x.data).astype(np.float32, copy=False)
    return x


# MOSTA
SLICE_FILES = [
    "E16.5_E1S1.MOSTA.h5ad",
    "E15.5_E1S2.MOSTA.h5ad",
    "E14.5_E1S1.MOSTA.h5ad",
    "E13.5_E1S3.MOSTA.h5ad",
    "E12.5_E1S1.MOSTA.h5ad",
    "E11.5_E1S1.MOSTA.h5ad",
    "E10.5_E2S1.MOSTA.h5ad",
    "E9.5_E1S1.MOSTA.h5ad",
]


def decode_strings(values: np.ndarray) -> np.ndarray:
    return np.asarray(
        [value.decode("utf-8") if isinstance(value, bytes) else str(value) for value in values],
        dtype=str,
    )


def read_index(handle: h5py.File, group_name: str) -> np.ndarray:
    group = handle[group_name]
    key = group.attrs["_index"]
    if isinstance(key, bytes):
        key = key.decode("utf-8")
    values = decode_strings(group[str(key)][:])
    unique = make_index_unique(pd.Index(values))
    return np.asarray(unique.astype(str), dtype=str)


def read_categorical(handle: h5py.File, path: str) -> np.ndarray:
    dataset = handle[path]
    if "categories" not in dataset.attrs:
        return decode_strings(dataset[:])
    categories = decode_strings(handle[dataset.attrs["categories"]][:])
    codes = np.asarray(dataset[:], dtype=np.int64)
    result = np.full(len(codes), "NA", dtype=f"<U{max(2, max(map(len, categories)))}")
    valid = (codes >= 0) & (codes < len(categories))
    result[valid] = categories[codes[valid]]
    return result


def read_count_csr(handle: h5py.File) -> sparse.csr_matrix:
    group = handle["layers/count"]
    shape = tuple(int(value) for value in group.attrs["shape"])
    matrix = sparse.csr_matrix(
        (
            np.asarray(group["data"][:]),
            np.asarray(group["indices"][:]),
            np.asarray(group["indptr"][:]),
        ),
        shape=shape,
    )
    matrix.sort_indices()
    return matrix


def inspect_and_select(
    path: Path,
    min_genes: int,
    min_cells: int,
    n_top_genes: int,
) -> dict:
    with h5py.File(path, "r") as handle:
        genes = read_index(handle, "var")
        counts = read_count_csr(handle)
    non_mito = ~np.char.startswith(genes, "mt-") & ~np.char.startswith(genes, "MT-")
    counts = counts[:, non_mito].tocsr()
    genes = genes[non_mito]
    selected_rows = np.flatnonzero(np.asarray(counts.getnnz(axis=1)).ravel() >= min_genes).astype(
        np.int64
    )
    counts = counts[selected_rows].tocsr()
    selected_gene_local = np.flatnonzero(
        np.asarray(counts.getnnz(axis=0)).ravel() >= min_cells
    ).astype(np.int64)
    counts = counts[:, selected_gene_local].tocsr()
    retained_gene_indices = np.flatnonzero(non_mito)[selected_gene_local]
    retained_genes = genes[selected_gene_local]

    hvg_data = ad.AnnData(X=counts)
    hvg_data.var_names = retained_genes
    sc.pp.highly_variable_genes(
        hvg_data,
        flavor="seurat_v3",
        n_top_genes=min(n_top_genes, hvg_data.n_vars),
    )
    hvg_names = np.asarray(hvg_data.var_names[hvg_data.var["highly_variable"]], dtype=str)
    return {
        "selected_rows": selected_rows,
        "retained_gene_indices": retained_gene_indices,
        "retained_gene_names": retained_genes,
        "hvg_names": hvg_names,
    }


def fit_pca(features: np.ndarray, output: Path) -> np.ndarray:
    n_obs, n_vars = features.shape
    chunk_size = 8192
    components = 64
    pca_path = output / "features_pca64.npy"
    feature_sum = np.zeros(n_vars, dtype=np.float64)
    feature_square = np.zeros(n_vars, dtype=np.float64)
    for start in range(0, n_obs, chunk_size):
        block = np.asarray(features[start : start + chunk_size], dtype=np.float32)
        feature_sum += block.sum(axis=0, dtype=np.float64)
        feature_square += np.square(block, dtype=np.float64).sum(axis=0, dtype=np.float64)
    feature_mean = feature_sum / n_obs
    feature_scale = np.sqrt(np.maximum(feature_square / n_obs - feature_mean**2, 1e-12))
    fit_size = min(65536, n_obs)
    fit_index = np.linspace(0, n_obs - 1, num=fit_size, dtype=np.int64)
    fit_data = np.asarray(features[fit_index], dtype=np.float32)
    fit_data -= feature_mean.astype(np.float32)
    fit_data /= feature_scale.astype(np.float32)
    pca = PCA(
        n_components=components,
        svd_solver="randomized",
        random_state=12345,
        iterated_power=3,
    ).fit(fit_data)
    del fit_data

    reduced = np.lib.format.open_memmap(
        pca_path,
        mode="w+",
        dtype=np.float32,
        shape=(n_obs, components),
    )
    mean32 = feature_mean.astype(np.float32)
    scale32 = feature_scale.astype(np.float32)
    for start in range(0, n_obs, chunk_size):
        stop = min(start + chunk_size, n_obs)
        block = np.asarray(features[start:stop], dtype=np.float32)
        transformed = pca.transform((block - mean32) / scale32).astype(np.float32)
        transformed /= np.clip(
            np.linalg.norm(transformed, axis=1, keepdims=True),
            1e-12,
            None,
        )
        reduced[start:stop] = transformed
    reduced.flush()
    return reduced


def exact_knn(
    coordinates: np.ndarray,
    knn_k: int,
    n_jobs: int,
) -> np.ndarray:
    coordinates = np.asarray(coordinates, dtype=np.float64)
    knn_k = int(knn_k)
    if knn_k < 1:
        raise ValueError("knn_k must be positive")
    if coordinates.shape[0] <= knn_k:
        raise ValueError(f"Every slice must contain more than K={knn_k} bins")
    estimator = NearestNeighbors(
        n_neighbors=knn_k + 1,
        algorithm="kd_tree",
        metric="euclidean",
        n_jobs=int(n_jobs),
    ).fit(coordinates)
    neighbors = estimator.kneighbors(coordinates, return_distance=False)
    chosen = np.empty((coordinates.shape[0], knn_k), dtype=np.int64)
    for row in range(coordinates.shape[0]):
        nonself = neighbors[row][neighbors[row] != row]
        if nonself.size < knn_k:
            raise RuntimeError(f"KNN query returned fewer than K={knn_k} nonself bins: {row}")
        chosen[row] = nonself[:knn_k]
    source = np.repeat(np.arange(coordinates.shape[0], dtype=np.int64), knn_k)
    directed = sparse.coo_matrix(
        (
            np.ones(source.size, dtype=np.uint8),
            (source, chosen.reshape(-1)),
        ),
        shape=(coordinates.shape[0], coordinates.shape[0]),
    ).tocsr()
    graph = directed.maximum(directed.T).tocsr()
    graph.setdiag(0)
    graph.eliminate_zeros()
    graph.sort_indices()
    row = np.repeat(
        np.arange(coordinates.shape[0], dtype=np.int64),
        np.diff(graph.indptr),
    )
    edge_index = np.vstack(
        [
            row,
            graph.indices.astype(np.int64, copy=False),
        ]
    )
    if np.any(np.bincount(edge_index[0], minlength=len(coordinates)) < knn_k):
        raise RuntimeError(f"A KNN{knn_k} node has degree below K after symmetrization")
    return edge_index


def edge_probabilities(
    reduced: np.ndarray,
    edge_index: np.ndarray,
    chunk_size: int,
) -> np.ndarray:
    row, col = edge_index
    distance = np.empty(row.size, dtype=np.float32)
    norms = np.sqrt(np.sum(np.asarray(reduced) ** 2, axis=1, dtype=np.float32))
    for start in range(0, row.size, max(int(chunk_size), 1)):
        stop = min(start + max(int(chunk_size), 1), row.size)
        local_row = row[start:stop]
        local_col = col[start:stop]
        numerator = np.einsum(
            "ij,ij->i",
            reduced[local_row],
            reduced[local_col],
            dtype=np.float32,
        )
        denominator = norms[local_row] * norms[local_col]
        similarity = np.divide(
            numerator,
            denominator,
            out=np.zeros_like(numerator),
            where=denominator > 0,
        )
        distance[start:stop] = np.clip(1.0 - similarity, 0.0, 2.0)
    row_max = np.full(reduced.shape[0], -np.inf, dtype=np.float32)
    np.maximum.at(row_max, row, distance)
    unscaled = np.exp(distance - row_max[row]).astype(np.float32)
    row_sum = np.bincount(row, weights=unscaled, minlength=reduced.shape[0]).astype(np.float32)
    probability = unscaled / np.clip(row_sum[row], 1e-30, None)
    check = np.bincount(row, weights=probability, minlength=reduced.shape[0])
    if not np.allclose(check, 1.0, rtol=1e-5, atol=1e-6):
        raise RuntimeError("KNN edge probabilities do not sum to one")
    return probability.astype(np.float32, copy=False)


def prepare_embryo_cache(config: dict, output: Path) -> dict:
    root = Path(config["data_root"])
    paths = [root / name for name in SLICE_FILES]
    selections = []
    for index, path in enumerate(paths):
        stage(index)
        logger.info("Selecting HVGs for %s", path.name)
        selections.append(inspect_and_select(path, min_genes=50, min_cells=50, n_top_genes=10000))

    hvg_sets = [set(selection["hvg_names"]) for selection in selections]
    shared_hvg = np.asarray(sorted(set.intersection(*hvg_sets)), dtype=str)
    if len(shared_hvg) != config["hvg"]:
        raise ValueError(f"Expected {config['hvg']} shared HVGs, found {len(shared_hvg)}")
    total_spots = sum(len(selection["selected_rows"]) for selection in selections)
    features = np.lib.format.open_memmap(
        output / "features_log1p.npy",
        mode="w+",
        dtype=np.float32,
        shape=(total_spots, len(shared_hvg)),
    )
    samples = []
    all_spatial = []
    all_labels = []
    all_barcodes = []
    all_annotations = []
    all_edges = []
    offset = 0

    for slice_index, (path, saved) in enumerate(zip(paths, selections)):
        name = path.name.replace(".MOSTA.h5ad", "")
        stage(len(paths) + slice_index)
        logger.info("Normalizing %s", name)
        selected_rows = saved["selected_rows"].astype(np.int64)
        retained_gene_indices = saved["retained_gene_indices"].astype(np.int64)
        retained_gene_names = saved["retained_gene_names"].astype(str)
        lookup = {gene: index for index, gene in enumerate(retained_gene_names)}
        shared_local = np.asarray([lookup[gene] for gene in shared_hvg], dtype=np.int64)

        with h5py.File(path, "r") as handle:
            counts = read_count_csr(handle)
            barcodes = read_index(handle, "obs")[selected_rows]
            annotations = read_categorical(handle, "obs/annotation")[selected_rows]
            spatial = np.asarray(handle["obsm/spatial"][:], dtype=np.float32)[selected_rows]
        counts = counts[selected_rows][:, retained_gene_indices].tocsr()
        totals = np.asarray(counts.sum(axis=1)).ravel().astype(np.float32)
        if np.any(totals <= 0):
            raise ValueError(f"{name}: filtered cell has zero library size")
        shared_counts = counts[:, shared_local].tocsr().astype(np.float32)
        for start in range(0, len(selected_rows), 4096):
            stop = min(start + 4096, len(selected_rows))
            block = (
                shared_counts[start:stop]
                .multiply((np.float32(1e4) / totals[start:stop])[:, None])
                .tocsr()
            )
            block.data = np.log1p(block.data).astype(np.float32, copy=False)
            features[offset + start : offset + stop] = block.toarray()

        all_spatial.append(spatial)
        all_labels.append(np.full(len(selected_rows), slice_index, dtype=np.int64))
        all_barcodes.append(np.char.add(np.char.add(name, "::"), barcodes))
        all_annotations.append(annotations)
        edges = exact_knn(spatial, config["knn"], n_jobs=1)
        all_edges.append(edges + offset)
        samples.append(
            {
                "sample": name,
                "sample_index": slice_index,
                "source_path": str(path),
                "selected_bins": len(selected_rows),
                "offset_start": offset,
                "offset_stop": offset + len(selected_rows),
                "knn_k": config["knn"],
                "knn_symmetric_edges": edges.shape[1],
            }
        )
        offset += len(selected_rows)
        del counts, shared_counts

    features.flush()
    barcodes = np.concatenate(all_barcodes)
    if len(np.unique(barcodes)) != total_spots:
        raise ValueError("Prefixed embryo barcodes are not unique")
    np.save(output / "spatial.npy", np.concatenate(all_spatial))
    np.save(output / "slice_labels.npy", np.concatenate(all_labels))
    np.save(output / "barcodes_prefixed.npy", barcodes)
    np.save(output / "ground_truth.npy", np.concatenate(all_annotations))
    np.save(output / "gene_names.npy", shared_hvg)
    edge_index = np.concatenate(all_edges, axis=1)
    stage(2 * len(paths))
    # The PCA result depends on the BLAS thread count; keep it fixed.
    with threadpool_limits(limits=min(64, len(os.sched_getaffinity(0))), user_api="blas"):
        reduced = fit_pca(features, output)
    probabilities = edge_probabilities(reduced, edge_index, chunk_size=200000)
    np.save(output / "edge_index.npy", edge_index)
    np.save(output / "edge_drop_probability.npy", probabilities)
    return {
        "data_root": str(root),
        "samples": samples,
        "total_cells": total_spots,
        "total_genes": len(shared_hvg),
        "num_slices": len(samples),
        "knn_k": config["knn"],
        "pca_components": 64,
        "pca_fit_sample_size": 65536,
        "pca_random_state": 12345,
        "total_symmetric_edges": edge_index.shape[1],
    }


# Xenium
def spatial_graph(spatial: np.ndarray, k: int) -> tuple[np.ndarray, float]:
    if len(spatial) <= k:
        raise ValueError(f"Xenium requires more than {k} cells per sample")
    distance, neighbors = cKDTree(spatial).query(spatial, k=k + 1, workers=1)
    rows = np.repeat(np.arange(len(spatial)), k)
    cols = neighbors[:, 1:].reshape(-1)
    graph = sparse.csr_matrix(
        (np.ones(rows.size, dtype=np.float32), (rows, cols)),
        shape=(len(spatial), len(spatial)),
    )
    graph = graph.maximum(graph.T).tocsr()
    graph.setdiag(0)
    graph.eliminate_zeros()
    graph.sort_indices()
    coo = graph.tocoo()
    edges = np.vstack((coo.row, coo.col)).astype(np.int64)
    return edges, float(np.median(distance[:, 1:].astype(np.float32)))


def edge_drop_probabilities(
    features: np.ndarray,
    edge_index: np.ndarray,
    seed: int,
) -> tuple[np.ndarray, dict]:
    components = min(64, features.shape[0] - 1, features.shape[1])
    if components < 1:
        raise ValueError("At least two cells are required")
    scaled = StandardScaler().fit_transform(features).astype(np.float32)
    reduced = (
        PCA(
            n_components=components,
            svd_solver="randomized",
            random_state=seed,
        )
        .fit_transform(scaled)
        .astype(np.float32)
    )
    del scaled
    reduced /= np.clip(np.linalg.norm(reduced, axis=1, keepdims=True), 1e-12, None)

    row, col = edge_index
    n_total = len(features)
    distance = np.empty(row.size, dtype=np.float32)
    for start in range(0, row.size, 500_000):
        stop = min(start + 500_000, row.size)
        cosine = np.einsum(
            "ij,ij->i",
            np.asarray(reduced[row[start:stop]], dtype=np.float32),
            np.asarray(reduced[col[start:stop]], dtype=np.float32),
            dtype=np.float32,
        )
        distance[start:stop] = np.clip(1.0 - cosine, 0.0, 2.0)
    probability = np.empty_like(distance)
    boundaries = np.searchsorted(row, np.arange(n_total + 1, dtype=np.int64))
    for node in range(n_total):
        start, stop = int(boundaries[node]), int(boundaries[node + 1])
        local = distance[start:stop]
        local_exp = np.exp(local - local.max())
        probability[start:stop] = local_exp / local_exp.sum()
    if not np.isfinite(probability).all():
        raise ValueError("Edge probabilities contain NaN/Inf")
    return probability, {
        "pca_components": int(components),
        "edge_distance_min": float(distance.min()),
        "edge_distance_mean": float(distance.mean()),
        "edge_distance_max": float(distance.max()),
        "drop_probability_min": float(probability.min()),
        "drop_probability_mean": float(probability.mean()),
        "drop_probability_max": float(probability.max()),
    }


def prepare_xenium_cache(config: dict, output: Path) -> dict:
    root = Path(config["data_root"])
    seed = 39788
    k = 15
    all_features = []
    all_spatial = []
    all_slice_labels = []
    all_prefixed_barcodes = []
    all_edge_index = []
    common_genes = None
    sample_rows = []
    offset = 0

    for sample_index, name in enumerate(config["slices"]):
        stage(sample_index)
        folder = root / name
        cells = pd.read_csv(folder / "cells.csv.gz", dtype={"cell_id": str})
        full_barcodes = cells["cell_id"].to_numpy(dtype=str)
        if len(np.unique(full_barcodes)) != len(full_barcodes):
            raise ValueError(f"{name}: duplicate cell identifiers")
        adata = sc.read_10x_h5(folder / "cell_feature_matrix.h5", gex_only=True)
        adata.obs_names = adata.obs_names.astype(str)
        if not np.array_equal(adata.obs_names.to_numpy(dtype=str), full_barcodes):
            raise AssertionError(f"{name}: cells.csv.gz and matrix barcodes differ")
        genes = np.asarray(adata.var_names.astype(str), dtype=str)
        if len(np.unique(genes)) != len(genes):
            raise ValueError(f"{name}: duplicate gene names")
        if common_genes is None:
            common_genes = genes
        elif not np.array_equal(common_genes, genes):
            raise ValueError("Xenium Gene Expression panels/order differ")

        selected = np.flatnonzero(cells["transcript_counts"].to_numpy() > 0).astype(np.int64)
        selected_barcodes = full_barcodes[selected]
        selected_cells = cells.iloc[selected]
        x = normalize_log1p(adata.X[selected])
        features = x.toarray().astype(np.float32, copy=False)
        spatial = selected_cells[["x_centroid", "y_centroid"]].to_numpy(np.float32)
        local_edge_index, median_distance = spatial_graph(spatial, k)
        global_edge_index = local_edge_index + offset

        prefixed = np.char.add(np.char.add(name, "::"), selected_barcodes)
        all_features.append(features)
        all_spatial.append(spatial)
        all_slice_labels.append(np.full(len(selected), sample_index, dtype=np.int64))
        all_prefixed_barcodes.append(prefixed)
        all_edge_index.append(global_edge_index)
        sample_rows.append(
            {
                "sample": name,
                "sample_index": sample_index,
                "raw_cells": int(adata.n_obs),
                "nonzero_transcript_cells": int(len(selected)),
                "zero_transcript_cells_removed": int(adata.n_obs - len(selected)),
                "selected_cells": int(len(selected)),
                "offset_start": int(offset),
                "offset_stop": int(offset + len(selected)),
                "genes": int(adata.n_vars),
                "knn_k": int(k),
                "symmetric_edges": local_edge_index.shape[1],
                "median_directed_knn_distance_um": median_distance,
            }
        )
        offset += len(selected)
    features = np.concatenate(all_features, axis=0)
    spatial = np.concatenate(all_spatial, axis=0)
    slice_labels = np.concatenate(all_slice_labels)
    barcodes = np.concatenate(all_prefixed_barcodes)
    edge_index = np.concatenate(all_edge_index, axis=1)
    order = np.lexsort((edge_index[1], edge_index[0]))
    edge_index = edge_index[:, order]
    if len(np.unique(barcodes)) != len(barcodes):
        raise ValueError("Prefixed merged barcodes are not unique")

    stage(len(sample_rows))
    logger.info("Computing Xenium edge probabilities")
    edge_probability, edge_summary = edge_drop_probabilities(features, edge_index, seed)
    np.save(output / "features_log1p.npy", features)
    np.save(output / "spatial.npy", spatial)
    np.save(output / "slice_labels.npy", slice_labels)
    np.save(output / "barcodes_prefixed.npy", barcodes)
    np.save(output / "gene_names.npy", common_genes)
    np.save(output / "edge_index.npy", edge_index)
    np.save(output / "edge_drop_probability.npy", edge_probability)

    return {
        "data_root": str(root),
        "pca_random_state": int(seed),
        "knn_k": int(k),
        "total_cells": int(len(features)),
        "total_genes": int(features.shape[1]),
        "total_symmetric_edges": int(edge_index.shape[1]),
        "samples": sample_rows,
        **edge_summary,
    }


# Visium HD
def image_inputs(config: dict, name: str) -> dict[str, Path]:
    folder = Path(config["data_root"]) / name
    return {
        "spatial_npy": folder / "spatial_coordinates_fullres_UNI2h_3p5x.npy",
        "image": folder / config["uni_embedding_filename"],
        "image_barcodes": folder / config["uni_barcode_filename"],
    }


def samples(config: dict) -> list[dict]:
    root = Path(config["data_root"])
    ids = {"P1CRC": "GSM8594567", "P2CRC": "GSM8594568", "P5CRC": "GSM8594569"}
    result = []
    for name in config["slices"]:
        result.append(
            {
                "name": name,
                "matrix": root / name / f"{ids[name]}_{name}_filtered_feature_bc_matrix.h5",
                **image_inputs(config, name),
            }
        )
    return result


def load_adata(sample: dict) -> tuple:
    adata = sc.read_10x_h5(sample["matrix"], gex_only=True)
    adata.obs_names = adata.obs_names.astype(str)
    adata.var_names = adata.var_names.astype(str)
    adata.var_names_make_unique()
    barcodes = adata.obs_names.to_numpy(dtype=str)
    genes = adata.var_names.to_numpy(dtype=str)
    if len(np.unique(barcodes)) != len(barcodes):
        raise ValueError(f"{sample['name']}: duplicate expression barcodes")
    if len(np.unique(genes)) != len(genes):
        raise ValueError(f"{sample['name']}: duplicate genes after make_unique")
    return adata, barcodes, genes


def align_spatial(sample: dict, barcodes: np.ndarray) -> np.ndarray:
    # Image features follow the HDF5 barcode order.
    spatial = np.load(sample["spatial_npy"], allow_pickle=False).astype(np.float32, copy=False)
    if spatial.shape != (len(barcodes), 2):
        raise ValueError(
            f"{sample['name']}: spatial {spatial.shape}, expected ({len(barcodes)}, 2)"
        )
    if not np.isfinite(spatial).all():
        raise ValueError(f"{sample['name']}: non-finite spatial coordinates")
    return spatial


def validate_image(sample: dict, barcodes: np.ndarray) -> tuple[int, int]:
    embedding = np.load(sample["image"], mmap_mode="r")
    image_barcodes = np.load(sample["image_barcodes"], allow_pickle=False).astype(str)
    if embedding.ndim == 3:
        if embedding.shape[1] != 1:
            raise ValueError(f"{sample['name']}: unsupported image shape {embedding.shape}")
        embedding = np.squeeze(embedding, axis=1)
    if embedding.shape != (len(barcodes), UNI2H_EMBEDDING_DIM):
        raise ValueError(
            f"{sample['name']}: image {embedding.shape}, "
            f"expected ({len(barcodes)}, {UNI2H_EMBEDDING_DIM})"
        )
    if len(np.unique(image_barcodes)) != len(image_barcodes):
        raise ValueError(f"{sample['name']}: duplicate image barcodes")
    if not np.array_equal(image_barcodes, barcodes):
        mismatch = np.flatnonzero(image_barcodes != barcodes)
        first = int(mismatch[0]) if len(mismatch) else -1
        raise ValueError(f"{sample['name']}: image barcode order mismatch at {first}")
    return int(embedding.shape[0]), int(embedding.shape[1])


def build_symmetric_knn(spatial: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    tree = cKDTree(spatial)
    distance, neighbor = tree.query(spatial, k=k + 1, workers=1)
    row = np.repeat(np.arange(len(spatial), dtype=np.int64), k)
    col = neighbor[:, 1:].reshape(-1).astype(np.int64, copy=False)
    directed_distance = distance[:, 1:].reshape(-1).astype(np.float32, copy=False)
    graph = sparse.coo_matrix(
        (
            np.ones(len(row), dtype=np.uint8),
            (row, col),
        ),
        shape=(len(spatial), len(spatial)),
    ).tocsr()
    graph = graph.maximum(graph.T).tocsr()
    graph.setdiag(0)
    graph.eliminate_zeros()
    graph.sort_indices()
    lengths = np.sqrt(
        np.sum(
            (
                spatial[np.repeat(np.arange(len(spatial)), np.diff(graph.indptr))]
                - spatial[graph.indices]
            )
            ** 2,
            axis=1,
        )
    ).astype(np.float32)
    edge_row = np.repeat(np.arange(len(spatial), dtype=np.int64), np.diff(graph.indptr))
    edge_index = np.vstack([edge_row, graph.indices.astype(np.int64, copy=False)])
    if graph.nnz != edge_index.shape[1]:
        raise AssertionError("KNN graph edge count mismatch")
    return edge_index, np.asarray(
        [
            float(np.median(directed_distance)),
            float(np.median(lengths)),
            float(np.mean(np.diff(graph.indptr))),
        ],
        dtype=np.float64,
    )


def fit_edge_probabilities(
    features: np.ndarray,
    edge_index: np.ndarray,
    output: Path,
    components: int,
    chunk_size: int,
) -> dict:
    n_obs, n_vars = features.shape
    feature_mean = np.zeros(n_vars, dtype=np.float64)
    feature_square = np.zeros(n_vars, dtype=np.float64)
    for start in range(0, n_obs, chunk_size):
        block = np.asarray(features[start : start + chunk_size], dtype=np.float32)
        feature_mean += block.sum(axis=0, dtype=np.float64)
        feature_square += np.square(block, dtype=np.float64).sum(axis=0, dtype=np.float64)
    feature_mean /= n_obs
    variance = feature_square / n_obs - feature_mean**2
    feature_scale = np.sqrt(np.maximum(variance, 1.0e-12))

    pca = IncrementalPCA(
        n_components=components,
        batch_size=chunk_size,
    )
    logger.info(
        f"Incremental PCA fit: n={n_obs:,}, p={n_vars}, components={components}",
    )
    for start in range(0, n_obs, chunk_size):
        block = np.asarray(features[start : start + chunk_size], dtype=np.float32)
        block = (block - feature_mean) / feature_scale
        pca.partial_fit(block)

    reduced_path = output / f"features_pca{components}.npy"
    reduced = np.lib.format.open_memmap(
        reduced_path,
        mode="w+",
        dtype=np.float32,
        shape=(n_obs, components),
    )
    for start in range(0, n_obs, chunk_size):
        stop = min(start + chunk_size, n_obs)
        block = np.asarray(features[start:stop], dtype=np.float32)
        block = (block - feature_mean) / feature_scale
        transformed = pca.transform(block).astype(np.float32)
        transformed /= np.clip(
            np.linalg.norm(transformed, axis=1, keepdims=True),
            1.0e-12,
            None,
        )
        reduced[start:stop] = transformed
    reduced.flush()

    row, col = edge_index
    distance = (1.0 - np.sum(reduced[row] * reduced[col], axis=1)).clip(0.0, 2.0).astype(np.float32)
    row_max = np.full(n_obs, -np.inf, dtype=np.float32)
    np.maximum.at(row_max, row, distance)
    unscaled = np.exp(distance - row_max[row]).astype(np.float32)
    row_sum = np.bincount(row, weights=unscaled, minlength=n_obs).astype(np.float32)
    probability = unscaled / np.clip(row_sum[row], 1.0e-30, None)
    if not np.isfinite(probability).all():
        raise ValueError("Edge probabilities contain NaN/Inf")
    np.save(output / "edge_drop_probability.npy", probability)
    return {
        "pca_components": components,
        "pca_explained_variance_ratio_sum": float(pca.explained_variance_ratio_.sum()),
        "edge_distance_min": float(distance.min()),
        "edge_distance_mean": float(distance.mean()),
        "edge_distance_max": float(distance.max()),
        "drop_probability_min": float(probability.min()),
        "drop_probability_mean": float(probability.mean()),
        "drop_probability_max": float(probability.max()),
    }


def prepare_crc_cache(config: dict, output: Path) -> dict:
    inputs = samples(config)
    hvg = 1000
    k = 3
    chunk_size = 32768
    components = 64
    started = time.time()

    gene_reference = None
    sum_gene = None
    sum_square_gene = None
    detected_gene = None
    sample_first_pass = []
    total_obs = 0

    for index, sample in enumerate(inputs):
        stage(index)
        logger.info(f"[{sample['name']}] first pass")
        adata, barcodes, genes = load_adata(sample)
        if gene_reference is None:
            gene_reference = genes
            sum_gene = np.zeros(len(genes), dtype=np.float64)
            sum_square_gene = np.zeros(len(genes), dtype=np.float64)
            detected_gene = np.zeros(len(genes), dtype=np.int64)
        elif not np.array_equal(gene_reference, genes):
            raise ValueError("P1CRC/P2CRC/P5CRC gene panel or order differs")
        image_shape = validate_image(sample, barcodes)
        spatial_full = align_spatial(sample, barcodes)
        totals = np.asarray(adata.X.sum(axis=1)).ravel()
        selected = np.flatnonzero(totals > 0).astype(np.int64)
        x = normalize_log1p(adata.X[selected])
        sum_gene += np.asarray(x.sum(axis=0)).ravel()
        sum_square_gene += np.asarray(x.power(2).sum(axis=0)).ravel()
        detected_gene += np.asarray((x > 0).sum(axis=0)).ravel()
        sample_first_pass.append(
            {
                "name": sample["name"],
                "raw_n_obs": int(adata.n_obs),
                "n_obs": int(len(selected)),
                "n_vars": int(adata.n_vars),
                "full_barcodes": barcodes,
                "selected": selected,
                "barcodes": barcodes[selected],
                "spatial": spatial_full[selected],
                "image_shape": image_shape,
            }
        )
        total_obs += int(len(selected))
        logger.info(
            f"[{sample['name']}] raw={adata.n_obs:,}; nonzero={len(selected):,}; "
            f"removed_zero={adata.n_obs - len(selected):,}",
        )
        del adata, x

    mean = sum_gene / total_obs
    variance = np.maximum(sum_square_gene / total_obs - mean**2, 0.0)
    dispersion = variance / np.maximum(mean, 1.0e-12)
    eligible = (detected_gene >= max(100, int(0.0001 * total_obs))) & ~np.char.startswith(
        gene_reference.astype(str), "MT-"
    )
    eligible_index = np.flatnonzero(eligible)
    if len(eligible_index) < hvg:
        raise ValueError(f"Only {len(eligible_index)} genes eligible for {hvg} HVGs")
    ranked = eligible_index[np.argsort(dispersion[eligible_index], kind="stable")[::-1]]
    selected_gene_index = np.sort(ranked[:hvg])
    selected_gene_names = gene_reference[selected_gene_index]
    np.save(output / "gene_names.npy", selected_gene_names)
    np.save(output / "selected_gene_indices.npy", selected_gene_index)
    pd.DataFrame(
        {
            "gene": gene_reference,
            "mean_log1p": mean,
            "variance_log1p": variance,
            "dispersion": dispersion,
            "detected_bins": detected_gene,
            "eligible": eligible,
            "selected_hvg": np.isin(np.arange(len(gene_reference)), selected_gene_index),
        }
    ).to_csv(output / "gene_statistics.csv.gz", index=False)
    logger.info(
        f"Selected {hvg} joint HVGs from {int(eligible.sum()):,} eligible genes",
    )

    feature_path = output / "features_log1p.npy"
    features = np.lib.format.open_memmap(
        feature_path,
        mode="w+",
        dtype=np.float32,
        shape=(total_obs, hvg),
    )
    all_spatial = []
    all_slice = []
    all_barcodes = []
    all_edges = []
    sample_rows = []
    offset = 0

    for sample_index, (sample, first) in enumerate(zip(inputs, sample_first_pass)):
        stage(len(inputs) + sample_index)
        logger.info(f"[{sample['name']}] materialize HVGs and KNN=3")
        adata, barcodes, genes = load_adata(sample)
        if not np.array_equal(barcodes, first["full_barcodes"]):
            raise AssertionError(f"{sample['name']}: barcode order changed")
        if not np.array_equal(genes, gene_reference):
            raise AssertionError(f"{sample['name']}: gene order changed")
        selected = first["selected"]
        selected_barcodes = first["barcodes"]
        x = normalize_log1p(adata.X[selected])[:, selected_gene_index]
        n_obs = len(selected)
        for start in range(0, n_obs, chunk_size):
            stop = min(start + chunk_size, n_obs)
            features[offset + start : offset + stop] = (
                x[start:stop].toarray().astype(np.float32, copy=False)
            )
        np.save(
            output / f"{sample['name']}_selected_rows.npy",
            selected,
        )
        np.save(
            output / f"{sample['name']}_selected_barcodes.npy",
            selected_barcodes,
        )
        local_edges, graph_stats = build_symmetric_knn(first["spatial"], k)
        all_edges.append(local_edges + offset)
        all_spatial.append(first["spatial"])
        all_slice.append(np.full(n_obs, sample_index, dtype=np.int64))
        all_barcodes.append(np.char.add(np.char.add(sample["name"], "::"), selected_barcodes))
        sample_rows.append(
            {
                "sample": sample["name"],
                "sample_index": sample_index,
                "raw_bins": int(first["raw_n_obs"]),
                "zero_count_bins_removed": int(first["raw_n_obs"] - n_obs),
                "selected_bins": n_obs,
                "offset_start": offset,
                "offset_stop": offset + n_obs,
                "raw_genes": int(adata.n_vars),
                "selected_hvg": hvg,
                "knn_k": k,
                "symmetric_edges": int(local_edges.shape[1]),
                "median_directed_knn_distance_pixels": float(graph_stats[0]),
                "median_symmetric_edge_distance_pixels": float(graph_stats[1]),
                "mean_symmetric_degree": float(graph_stats[2]),
                "image_embedding_path": str(sample["image"]),
                "image_barcode_path": str(sample["image_barcodes"]),
                "image_rows": first["image_shape"][0],
                "image_dimensions": first["image_shape"][1],
                "selected_rows_path": str(output / f"{sample['name']}_selected_rows.npy"),
                "selected_barcodes_path": str(output / f"{sample['name']}_selected_barcodes.npy"),
            }
        )
        offset += n_obs
        del adata, x

    features.flush()
    spatial = np.concatenate(all_spatial).astype(np.float32, copy=False)
    slice_labels = np.concatenate(all_slice)
    barcodes = np.concatenate(all_barcodes)
    edge_index = np.concatenate(all_edges, axis=1)
    order = np.lexsort((edge_index[1], edge_index[0]))
    edge_index = edge_index[:, order]
    if len(np.unique(barcodes)) != total_obs:
        raise ValueError("Prefixed barcodes are not unique")
    np.save(output / "spatial.npy", spatial)
    np.save(output / "slice_labels.npy", slice_labels)
    np.save(output / "barcodes_prefixed.npy", barcodes)
    np.save(output / "edge_index.npy", edge_index)

    stage(6)
    logger.info("Computing edge dropout probabilities")
    edge_summary = fit_edge_probabilities(
        features,
        edge_index,
        output,
        components,
        chunk_size,
    )
    return {
        "num_hvg": hvg,
        "knn_k": k,
        "total_cells": total_obs,
        "total_genes": hvg,
        "total_symmetric_edges": int(edge_index.shape[1]),
        "elapsed_seconds": time.time() - started,
        "samples": sample_rows,
        **edge_summary,
    }


def main() -> None:
    adapter, config, directory = json.load(sys.stdin)
    if adapter == "embryo":
        prepare = prepare_embryo_cache
    elif adapter == "xenium":
        prepare = prepare_xenium_cache
    elif adapter == "visium_hd":
        prepare = prepare_crc_cache
    else:
        raise ValueError(f"No disk preparation recipe for {adapter}")

    logging.basicConfig(level=logging.INFO)
    output = Path(directory)
    target = Path(config["prepared_path"])
    np.random.seed({"embryo": 1234, "xenium": 39788, "visium_hd": 12345}[adapter])
    metadata = prepare(config, output)
    metadata["output"] = str(target)
    for sample in metadata["samples"]:
        for key in ("selected_rows_path", "selected_barcodes_path"):
            if key in sample:
                sample[key] = str(target / Path(sample[key]).name)
    pd.DataFrame(metadata["samples"]).to_csv(output / "sample_summary.csv", index=False)
    (output / "preparation_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
