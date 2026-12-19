from __future__ import annotations

from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import ot
from scipy import sparse
from scipy.special import softmax
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


def build_spatial_knn_graph(coordinates: np.ndarray, knn: int) -> np.ndarray:
    """Construct the spatial graph for one slice."""
    coordinates = np.asarray(coordinates, dtype=np.float64)
    if coordinates.shape[0] <= int(knn):
        raise ValueError("KNN must be smaller than every selected slice")
    distance = ot.dist(coordinates, coordinates, metric="euclidean")
    neighbors = np.argsort(distance, axis=1)[:, 1 : int(knn) + 1]
    row = np.repeat(np.arange(coordinates.shape[0], dtype=np.int64), int(knn))
    col = neighbors.reshape(-1).astype(np.int64, copy=False)
    directed = sparse.coo_matrix(
        (np.ones(row.size, dtype=np.uint8), (row, col)),
        shape=(coordinates.shape[0], coordinates.shape[0]),
    ).tocsr()
    graph = directed.maximum(directed.T).tocsr()
    graph.setdiag(0)
    graph.eliminate_zeros()
    graph.sort_indices()
    result_row = np.repeat(
        np.arange(coordinates.shape[0], dtype=np.int64),
        np.diff(graph.indptr),
    )
    result = np.vstack(
        [
            result_row,
            graph.indices.astype(np.int64, copy=False),
        ]
    )
    del distance, directed, graph
    return result


def gene_edge_probabilities(
    features: np.ndarray,
    edge_index: np.ndarray,
    components: int,
    random_state: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Return PCA features and per-node edge-dropout probabilities."""
    scaled = StandardScaler().fit_transform(features)
    used_components = min(int(components), *scaled.shape)
    reduced = PCA(
        n_components=used_components,
        random_state=int(random_state),
    ).fit_transform(scaled)
    reduced = np.asarray(reduced, dtype=np.float32)
    del scaled

    row, col = edge_index
    norm = np.linalg.norm(reduced, axis=1)
    denominator = norm[row] * norm[col]
    similarity = np.divide(
        np.einsum("ij,ij->i", reduced[row], reduced[col]),
        denominator,
        out=np.zeros(row.size, dtype=np.float32),
        where=denominator > 0,
    )
    distance = np.clip(1.0 - similarity, 0.0, 2.0)
    probability = np.empty(row.size, dtype=np.float32)
    boundaries = np.r_[0, np.flatnonzero(np.diff(row)) + 1, row.size]
    for start, stop in zip(boundaries[:-1], boundaries[1:]):
        probability[start:stop] = softmax(distance[start:stop]).astype(np.float32, copy=False)
    row_sum = np.bincount(row, weights=probability, minlength=features.shape[0])
    if not np.allclose(row_sum, 1.0, rtol=1e-5, atol=1e-6):
        raise ValueError("Edge probabilities do not sum to one per node")
    return reduced, probability


# The in-memory and cached (Visium HD) priors keep separate implementations
# because their float32/float64 arithmetic differs.
MAD_TO_SD = 1.4826
IQR_TO_SD = 1.349
FUSION_PRIOR_CACHE = "fusion_prior.npy"


def _robust_scale(local: np.ndarray) -> np.float32:
    local = np.asarray(local, dtype=np.float32)
    centered = local - np.float32(np.median(local))
    scale = np.float32(MAD_TO_SD) * np.float32(np.median(np.abs(centered)))
    if scale <= np.float32(1e-12):
        quantiles = np.asarray(np.quantile(local, [0.25, 0.75]), dtype=np.float32)
        scale = (quantiles[1] - quantiles[0]) / np.float32(IQR_TO_SD)
    if scale <= np.float32(1e-12):
        scale = np.float32(local.std(dtype=np.float32))
    return scale if scale > np.float32(1e-12) else np.float32(1)


def _cosine_on_edges_chunked(
    embedding: np.ndarray,
    row: np.ndarray,
    col: np.ndarray,
    chunk_size: int,
) -> np.ndarray:
    embedding = np.ascontiguousarray(embedding, dtype=np.float32)
    norms = np.sqrt(np.sum(embedding * embedding, axis=1, dtype=np.float32))
    result = np.empty(row.size, dtype=np.float32)
    used_chunk = max(int(chunk_size), 1)
    for start in range(0, row.size, used_chunk):
        stop = min(start + used_chunk, row.size)
        local_row = row[start:stop]
        local_col = col[start:stop]
        numerator = np.sum(
            embedding[local_row] * embedding[local_col],
            axis=1,
            dtype=np.float32,
        )
        denominator = norms[local_row] * norms[local_col]
        result[start:stop] = np.divide(
            numerator,
            denominator,
            out=np.zeros_like(numerator, dtype=np.float32),
            where=denominator > np.float32(1e-15),
        )
    return np.clip(result, np.float32(-1), np.float32(1)).astype(np.float32, copy=False)


def _row_robust_linear(
    values: np.ndarray,
    row: np.ndarray,
    col: np.ndarray,
    num_nodes: int,
) -> np.ndarray:
    values = np.asarray(values, dtype=np.float32)
    order = np.lexsort((col, row))
    sorted_row = row[order]
    sorted_col = col[order]
    sorted_values = values[order]
    sorted_output = np.zeros_like(sorted_values, dtype=np.float32)
    starts = np.searchsorted(sorted_row, np.arange(num_nodes), side="left")
    stops = np.searchsorted(sorted_row, np.arange(num_nodes), side="right")
    for node in range(int(num_nodes)):
        start, stop = int(starts[node]), int(stops[node])
        if start == stop:
            continue
        nonself = sorted_col[start:stop] != node
        if not np.any(nonself):
            continue
        local = sorted_values[start:stop][nonself]
        normalized = (local - np.float32(local.mean(dtype=np.float32))) / _robust_scale(local)
        local_output = sorted_output[start:stop]
        local_output[nonself] = normalized
    inverse = np.empty_like(order)
    inverse[order] = np.arange(order.size)
    return sorted_output[inverse]


def build_fusion_prior(data: dict, config: dict) -> np.ndarray:
    """Combine locally scaled gene and image similarities on each edge."""
    row, col = data["edge_index"]
    if float(config["prior_mix_gamma"]) == 0.0:
        return np.zeros(row.size, dtype=np.float32)

    nonself = row != col
    gene_raw = np.zeros(row.size, dtype=np.float32)
    uni_raw = np.zeros(row.size, dtype=np.float32)
    chunk_size = 10_000
    gene_raw[nonself] = _cosine_on_edges_chunked(
        data["features_pca"], row[nonself], col[nonself], chunk_size
    )
    uni_raw[nonself] = _cosine_on_edges_chunked(
        data["image_features"], row[nonself], col[nonself], chunk_size
    )
    gene_std = _row_robust_linear(gene_raw, row, col, data["features"].shape[0])
    uni_std = _row_robust_linear(uni_raw, row, col, data["features"].shape[0])
    gene_weight = np.float32(config["gene_weight"])
    uni_weight = np.float32(config["uni_weight"])
    weight_sum = gene_weight + uni_weight
    if gene_weight < 0 or uni_weight < 0 or weight_sum <= 0:
        raise ValueError("gene_weight and uni_weight must be nonnegative")
    gene_weight = gene_weight / weight_sum
    uni_weight = uni_weight / weight_sum
    values = (gene_weight * gene_std + uni_weight * uni_std).astype(np.float32, copy=False)
    values[row == col] = 0.0
    if not np.isfinite(values).all():
        raise ValueError("Fusion prior contains NaN or Inf")
    return values


def _load_selected_uni(data: dict, config: dict) -> np.ndarray:
    from .preprocessing import image_inputs

    prepared = Path(config["prepared_path"])
    result = None
    prefixed = data["barcodes"].astype(str)
    for row in data["metadata"]["samples"]:
        sample = str(row["sample"])
        start, stop = int(row["offset_start"]), int(row["offset_stop"])

        inputs = image_inputs(config, sample)
        embedding_path = inputs["image"]
        barcode_path = inputs["image_barcodes"]
        selected_rows = np.load(prepared / f"{sample}_selected_rows.npy").astype(
            np.int64, copy=False
        )
        selected_barcodes = np.load(
            prepared / f"{sample}_selected_barcodes.npy", allow_pickle=True
        ).astype(str)
        full_barcodes = np.load(barcode_path, allow_pickle=True).astype(str)
        if selected_rows.shape != (stop - start,) or not np.array_equal(
            full_barcodes[selected_rows], selected_barcodes
        ):
            raise ValueError(f"{sample}: UNI barcode selection mismatch")
        if not np.array_equal(prefixed[start:stop], np.char.add(sample + "::", selected_barcodes)):
            raise ValueError(f"{sample}: prepared cell/UNI order mismatch")
        embedding = np.load(embedding_path, mmap_mode="r")
        if embedding.shape[0] != full_barcodes.size:
            raise ValueError(f"{sample}: UNI embedding/barcode length mismatch")
        if result is None:
            result = np.empty((len(prefixed), embedding.shape[1]), dtype=np.float32)
        elif embedding.shape[1] != result.shape[1]:
            raise ValueError("UNI embedding dimensions differ between slices")
        result[start:stop] = np.asarray(embedding[selected_rows], dtype=np.float32)
    if result is None or not np.isfinite(result).all():
        raise ValueError("UNI embedding is missing or contains NaN/Inf")
    return result


def _edge_cosine(
    embedding: np.ndarray, row: np.ndarray, col: np.ndarray, chunk_size: int
) -> np.ndarray:
    norms = np.maximum(np.linalg.norm(embedding, axis=1), np.float32(1e-12))
    result = np.empty(row.size, dtype=np.float32)
    for start in range(0, row.size, int(chunk_size)):
        stop = min(start + int(chunk_size), row.size)
        left, right = embedding[row[start:stop]], embedding[col[start:stop]]
        numerator = np.einsum("ij,ij->i", left, right, dtype=np.float32)
        result[start:stop] = numerator / (norms[row[start:stop]] * norms[col[start:stop]])
    return result


def _row_robust_standardize(
    values: np.ndarray, row: np.ndarray, col: np.ndarray, num_nodes: int
) -> np.ndarray:
    order = np.lexsort((col, row))
    sorted_row, sorted_col, sorted_value = row[order], col[order], values[order]
    out = np.zeros_like(sorted_value, dtype=np.float32)
    starts = np.searchsorted(sorted_row, np.arange(num_nodes), side="left")
    stops = np.searchsorted(sorted_row, np.arange(num_nodes), side="right")
    for node in range(num_nodes):
        start, stop = int(starts[node]), int(stops[node])
        if stop == start:
            continue
        local_col, local = sorted_col[start:stop], sorted_value[start:stop]
        nonself = local_col != node
        if not np.any(nonself):
            continue
        reliable = local[nonself]
        median = np.median(reliable)
        scale = MAD_TO_SD * float(np.median(np.abs(reliable - median)))
        if scale <= 1e-12:
            scale = float((np.quantile(reliable, 0.75) - np.quantile(reliable, 0.25)) / IQR_TO_SD)
        if scale <= 1e-12:
            scale = float(reliable.std())
        if scale <= 1e-12:
            scale = 1.0
        out[start:stop] = (local - reliable.mean()) / scale
        out[start:stop][~nonself] = 0.0
    inverse = np.empty_like(order)
    inverse[order] = np.arange(order.size)
    return out[inverse]


def build_cached_fusion_prior(data: dict, config: dict) -> np.ndarray:
    """Fusion prior for large prepared datasets, stored next to the prepared arrays."""
    cache_path = Path(config["prepared_path"]) / FUSION_PRIOR_CACHE
    if cache_path.exists():
        cached = np.load(cache_path, mmap_mode="r")
        if cached.shape != (data["edge_index"].shape[1],) or not np.isfinite(cached).all():
            raise ValueError("Cached fusion prior has invalid length or non-finite values")
        return np.asarray(cached, dtype=np.float32)
    row, col = data["edge_index"]
    components = min(int(config["pca_components"]), *data["features"].shape)
    precomputed_pca = Path(config["prepared_path"]) / f"features_pca{components}.npy"
    if precomputed_pca.exists():
        gene = np.load(precomputed_pca, mmap_mode="r")
        if gene.shape != (data["features"].shape[0], components):
            raise ValueError("precomputed incremental PCA shape mismatch")
    else:
        scaled = (
            StandardScaler(copy=True).fit_transform(data["features"]).astype(np.float32, copy=False)
        )
        gene = (
            PCA(
                n_components=components,
                svd_solver="randomized",
                random_state=int(config["pca_random_state"]),
            )
            .fit_transform(scaled)
            .astype(np.float32, copy=False)
        )
        del scaled
    uni = _load_selected_uni(data, config)
    chunk = 100_000
    gene_cos, uni_cos = _edge_cosine(gene, row, col, chunk), _edge_cosine(uni, row, col, chunk)
    del gene, uni
    num_nodes = data["features"].shape[0]
    gene_std = _row_robust_standardize(gene_cos, row, col, num_nodes)
    uni_std = _row_robust_standardize(uni_cos, row, col, num_nodes)
    values = (
        float(config["gene_weight"]) * gene_std + float(config["uni_weight"]) * uni_std
    ).astype(np.float32, copy=False)
    values[row == col] = 0.0
    if not np.isfinite(values).all():
        raise ValueError("Fusion prior contains NaN or Inf")
    # Publish the prior atomically for concurrent readers.
    with NamedTemporaryFile(dir=cache_path.parent, delete=False) as handle:
        temporary = Path(handle.name)
        try:
            np.save(handle, values)
            handle.flush()
            temporary.replace(cache_path)
        finally:
            temporary.unlink(missing_ok=True)
    return values


def disabled_prior(data: dict, config: dict) -> np.ndarray:
    if float(config["prior_mix_gamma"]) != 0.0:
        raise ValueError("This adapter has no histology prior; set prior_mix_gamma to 0")
    return np.zeros(data["edge_index"].shape[1], dtype=np.float32)
