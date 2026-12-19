from __future__ import annotations

import gc
import itertools
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import numpy as np
import torch
from sklearn.neighbors import NearestNeighbors

# Use distinct random streams for each slice pair and query direction.
_REFRESH_SEED_STRIDE = 1009
_PAIR_SEED_STRIDE = 104729
_REVERSE_QUERY_SEED_OFFSET = 49999
_NNDESCENT_MIN_NEIGHBORS = 32
_FALLBACK_SAMPLE_SIZE = 64
_FALLBACK_SCAN_SIZE = 4096
_DISTANCE_CHUNK = 200_000
_NEGATIVE_SELECTION_CHUNK = 8192


@dataclass(frozen=True)
class MNNTriplets:
    """Anchor, positive and negative row indices."""

    anchor: np.ndarray
    positive: np.ndarray
    negative: np.ndarray

    def __post_init__(self) -> None:
        lengths = {self.anchor.size, self.positive.size, self.negative.size}
        if len(lengths) != 1:
            raise ValueError("anchor/positive/negative lengths differ")
        for value in (self.anchor, self.positive, self.negative):
            if value.dtype != np.int64:
                raise TypeError("triplet indices must be np.int64")

    def to_torch(self, device: torch.device) -> tuple[torch.Tensor, ...]:
        return tuple(
            torch.as_tensor(value, dtype=torch.long, device=device)
            for value in (self.anchor, self.positive, self.negative)
        )


def _slice_pairs(
    num_slices: int,
    pairs: Iterable[Sequence[int]] | None,
) -> list[tuple[int, int]]:
    if pairs is None:
        return list(itertools.combinations(range(num_slices), 2))
    result = []
    for pair in pairs:
        if len(pair) != 2:
            raise ValueError(f"Invalid slice pair: {pair}")
        left, right = int(pair[0]), int(pair[1])
        if left == right or min(left, right) < 0 or max(left, right) >= num_slices:
            raise ValueError(f"Invalid slice pair: {pair}")
        result.append((left, right))
    return result


def _knn_query(query: np.ndarray, reference: np.ndarray, k: int, *, distances: bool = True):
    query = np.ascontiguousarray(query, dtype=np.float32)
    reference = np.ascontiguousarray(reference, dtype=np.float32)
    if query.ndim != 2 or reference.ndim != 2 or query.shape[1] != reference.shape[1]:
        raise ValueError("query/reference embedding shapes are incompatible")
    if reference.shape[0] == 0:
        indices = np.empty((query.shape[0], 0), dtype=np.int64)
        return (np.empty(indices.shape, dtype=np.float32), indices) if distances else indices
    used_k = min(max(int(k), 1), reference.shape[0])
    estimator = NearestNeighbors(
        n_neighbors=used_k,
        metric="minkowski",
        p=2,
        algorithm="auto",
        n_jobs=-1,
    )
    estimator.fit(reference)
    if not distances:
        return estimator.kneighbors(query, return_distance=False).astype(np.int64, copy=False)
    distance, indices = estimator.kneighbors(query, return_distance=True)
    return np.asarray(distance, dtype=np.float32), np.asarray(indices, dtype=np.int64)


def _mutual_pairs(
    left_embedding: np.ndarray,
    right_embedding: np.ndarray,
    left_global: np.ndarray,
    right_global: np.ndarray,
    k: int,
) -> list[tuple[int, int]]:
    left_to_right = _knn_query(left_embedding, right_embedding, k, distances=False)
    right_to_left = _knn_query(right_embedding, left_embedding, k, distances=False)
    forward = {
        (int(left_local), int(right_local))
        for left_local, neighbors in enumerate(left_to_right)
        for right_local in neighbors
    }
    reverse = {
        (int(left_local), int(right_local))
        for right_local, neighbors in enumerate(right_to_left)
        for left_local in neighbors
    }
    return sorted(
        (int(left_global[left]), int(right_global[right]))
        for left, right in forward.intersection(reverse)
    )


def build_staligner_triplets(
    embedding: np.ndarray,
    slice_codes: np.ndarray,
    *,
    k: int = 100,
    slice_pairs: Iterable[Sequence[int]] | None = None,
    random_seed: int = 666,
) -> MNNTriplets:
    """Build STAligner-style triplets across slice pairs."""
    embedding = np.ascontiguousarray(embedding, dtype=np.float32)
    slice_codes = np.asarray(slice_codes, dtype=np.int64)
    if embedding.ndim != 2 or embedding.shape[0] != slice_codes.size:
        raise ValueError("embedding/slice_codes shape mismatch")
    if not np.isfinite(embedding).all():
        raise ValueError("embedding contains NaN/Inf")

    unique_slices = np.unique(slice_codes)
    if not np.array_equal(unique_slices, np.arange(unique_slices.size)):
        raise ValueError("slice_codes must be consecutive and zero-based")
    pairs = _slice_pairs(unique_slices.size, slice_pairs)
    rng = np.random.default_rng(int(random_seed))
    all_anchor: list[int] = []
    all_positive: list[int] = []
    all_negative: list[int] = []

    by_slice = {
        code: np.flatnonzero(slice_codes == code).astype(np.int64, copy=False)
        for code in unique_slices
    }
    for left_code, right_code in pairs:
        left_global = by_slice[left_code]
        right_global = by_slice[right_code]
        mutual = _mutual_pairs(
            embedding[left_global],
            embedding[right_global],
            left_global,
            right_global,
            k,
        )
        partners: dict[int, list[int]] = {}
        for left, right in mutual:
            partners.setdefault(left, []).append(right)
            partners.setdefault(right, []).append(left)

        for anchor in sorted(partners):
            candidates = np.asarray(sorted(set(partners[anchor])), dtype=np.int64)
            delta = embedding[candidates] - embedding[anchor]
            distance = np.einsum("ij,ij->i", delta, delta, dtype=np.float32)
            order = np.lexsort((candidates, distance))
            positive = int(candidates[order[0]])
            pool = by_slice[int(slice_codes[anchor])]
            negative = int(pool[rng.integers(0, pool.size)])
            all_anchor.append(int(anchor))
            all_positive.append(positive)
            all_negative.append(negative)

    if not all_anchor:
        raise RuntimeError("No cross-slice mutual-nearest-neighbour anchors were found")
    return MNNTriplets(
        anchor=np.asarray(all_anchor, dtype=np.int64),
        positive=np.asarray(all_positive, dtype=np.int64),
        negative=np.asarray(all_negative, dtype=np.int64),
    )


def exact_mnn_triplets(
    embedding: np.ndarray,
    slice_codes: np.ndarray,
    config: dict,
    refresh_number: int,
) -> MNNTriplets:
    """Exact MNN triplets with random same-slice negatives."""
    return build_staligner_triplets(
        embedding,
        slice_codes,
        k=int(config["mnn_k"]),
        slice_pairs=config.get("mnn_slice_pairs"),
        random_seed=int(config["mnn_random_seed"]) + int(refresh_number),
    )


def _pynndescent_query(
    query: np.ndarray, reference: np.ndarray, k: int, seed: int, n_jobs: int = -1
) -> tuple[np.ndarray, np.ndarray]:
    from pynndescent import NNDescent

    used_k = min(max(int(k), 1), reference.shape[0])
    index = NNDescent(
        np.ascontiguousarray(reference, dtype=np.float32),
        n_neighbors=max(used_k, min(_NNDESCENT_MIN_NEIGHBORS, reference.shape[0])),
        metric="euclidean",
        random_state=int(seed),
        low_memory=True,
        n_jobs=int(n_jobs),
    )
    index.prepare()
    neighbors, distances = index.query(np.ascontiguousarray(query, dtype=np.float32), k=used_k)
    return neighbors.astype(np.int64, copy=False), distances.astype(np.float32, copy=False)


def approximate_mnn_triplets(
    embedding: np.ndarray,
    slice_codes: np.ndarray,
    config: dict,
    refresh_number: int,
) -> MNNTriplets:
    """Approximate (PyNNDescent) MNN triplets for large datasets."""
    unique_codes = np.unique(slice_codes)
    if not np.array_equal(unique_codes, np.arange(len(config["slices"]))):
        raise ValueError("slice_codes must be consecutive and match configured slices")
    configured_pairs = config.get("mnn_slice_pairs")
    if configured_pairs is None:
        pairs = list(itertools.combinations(range(len(config["slices"])), 2))
    else:
        pairs = [(int(left), int(right)) for left, right in configured_pairs]
    k = int(config["mnn_k"])
    base_seed = int(config["mnn_random_seed"]) + int(refresh_number) * _REFRESH_SEED_STRIDE
    all_anchor, all_positive, all_negative = [], [], []

    for pair_number, (left_code, right_code) in enumerate(pairs):
        left_global = np.flatnonzero(slice_codes == left_code).astype(np.int64, copy=False)
        right_global = np.flatnonzero(slice_codes == right_code).astype(np.int64, copy=False)
        pair_seed = base_seed + pair_number * _PAIR_SEED_STRIDE
        lr, _ = _pynndescent_query(embedding[left_global], embedding[right_global], k, pair_seed)
        rl, _ = _pynndescent_query(
            embedding[right_global],
            embedding[left_global],
            k,
            pair_seed + _REVERSE_QUERY_SEED_OFFSET,
        )
        n_right = right_global.size
        forward_key = np.repeat(
            np.arange(left_global.size, dtype=np.int64), lr.shape[1]
        ) * n_right + lr.reshape(-1)
        reverse_key = rl.reshape(-1) * n_right + np.repeat(
            np.arange(right_global.size, dtype=np.int64), rl.shape[1]
        )
        mutual_key = np.intersect1d(forward_key, reverse_key, assume_unique=False)
        del forward_key, reverse_key, lr, rl
        if mutual_key.size == 0:
            raise RuntimeError(
                f"Approximate MNN search found no mutual pair for {left_code}->{right_code}"
            )
        left_local = mutual_key // n_right
        right_local = mutual_key % n_right
        pair_distance = np.empty(mutual_key.size, dtype=np.float32)
        chunk = _DISTANCE_CHUNK
        for start in range(0, mutual_key.size, chunk):
            stop = min(start + chunk, mutual_key.size)
            delta = (
                embedding[left_global[left_local[start:stop]]]
                - embedding[right_global[right_local[start:stop]]]
            )
            pair_distance[start:stop] = np.einsum("ij,ij->i", delta, delta, dtype=np.float32)
        left_order = np.lexsort((right_local, pair_distance, left_local))
        left_first = left_order[np.unique(left_local[left_order], return_index=True)[1]]
        right_order = np.lexsort((left_local, pair_distance, right_local))
        right_first = right_order[np.unique(right_local[right_order], return_index=True)[1]]
        anchors = np.concatenate(
            [
                left_global[left_local[left_first]],
                right_global[right_local[right_first]],
            ]
        ).astype(np.int64, copy=False)
        positives = np.concatenate(
            [
                right_global[right_local[left_first]],
                left_global[left_local[right_first]],
            ]
        ).astype(np.int64, copy=False)
        rng = np.random.default_rng(pair_seed)
        negatives = np.empty_like(anchors)
        for code, pool in ((left_code, left_global), (right_code, right_global)):
            which = np.flatnonzero(slice_codes[anchors] == code)
            negatives[which] = pool[rng.integers(0, pool.size, size=which.size)]
        all_anchor.append(anchors)
        all_positive.append(positives)
        all_negative.append(negatives)
        del mutual_key, left_local, right_local, pair_distance
        gc.collect()

    if not all_anchor:
        raise RuntimeError("No slice pair was configured for MNN mining")
    return MNNTriplets(
        np.concatenate(all_anchor).astype(np.int64, copy=False),
        np.concatenate(all_positive).astype(np.int64, copy=False),
        np.concatenate(all_negative).astype(np.int64, copy=False),
    )


def _mutual_pair_data(
    left_embedding: np.ndarray,
    right_embedding: np.ndarray,
    left_global: np.ndarray,
    right_global: np.ndarray,
    k: int,
) -> tuple[
    list[tuple[int, int]],
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    left_distance, left_to_right = _knn_query(left_embedding, right_embedding, k)
    right_distance, right_to_left = _knn_query(right_embedding, left_embedding, k)
    forward = {
        (int(left_local), int(right_local))
        for left_local, neighbors in enumerate(left_to_right)
        for right_local in neighbors
    }
    reverse = {
        (int(left_local), int(right_local))
        for right_local, neighbors in enumerate(right_to_left)
        for left_local in neighbors
    }
    mutual = sorted(
        (int(left_global[left]), int(right_global[right]))
        for left, right in forward.intersection(reverse)
    )
    return (
        mutual,
        left_distance,
        left_to_right,
        right_distance,
        right_to_left,
    )


def _choose_negative(
    *,
    anchor: int,
    positive: int,
    positive_distance: float,
    mutual_partners: np.ndarray,
    knn_candidates: np.ndarray,
    knn_distances: np.ndarray,
    target_pool: np.ndarray,
    embedding: np.ndarray,
    margin: float,
    min_gap_fraction: float,
    max_gap_fraction: float,
    rng: np.random.Generator,
) -> int:
    lower = float(positive_distance) + float(min_gap_fraction) * float(margin)
    upper = float(positive_distance) + float(max_gap_fraction) * float(margin)

    mutual_partners = np.asarray(mutual_partners, dtype=np.int64)
    candidates = np.asarray(knn_candidates, dtype=np.int64)
    distances = np.asarray(knn_distances, dtype=np.float32)
    allowed = (candidates != int(positive)) & ~np.isin(
        candidates,
        mutual_partners,
        assume_unique=False,
    )

    def random_one(mask: np.ndarray) -> int:
        choices = np.flatnonzero(mask)
        selected = int(choices[rng.integers(0, choices.size)])
        return int(candidates[selected])

    primary = allowed & (distances >= lower) & (distances < upper)
    if np.any(primary):
        return random_one(primary)

    thresholded = allowed & (distances >= lower)
    if np.any(thresholded):
        return random_one(thresholded)

    candidates = np.asarray(target_pool, dtype=np.int64)
    allowed = (candidates != int(positive)) & ~np.isin(
        candidates,
        mutual_partners,
        assume_unique=False,
    )
    if not np.any(allowed):
        raise RuntimeError("No non-MNN negative exists in the positive slice")
    delta = embedding[candidates] - embedding[int(anchor)]
    squared = np.einsum("ij,ij->i", delta, delta, dtype=np.float32)
    distances = np.sqrt(squared).astype(np.float32, copy=False)

    primary = allowed & (distances >= lower) & (distances < upper)
    if np.any(primary):
        return random_one(primary)

    thresholded = allowed & (distances >= lower)
    if np.any(thresholded):
        return random_one(thresholded)

    # Fall back to the farthest valid negative when the margin is infeasible.
    valid = np.flatnonzero(allowed)
    order = np.lexsort((candidates[valid], -distances[valid]))
    selected = int(valid[order[0]])
    return int(candidates[selected])


def build_mnn_aware_triplets(
    embedding: np.ndarray,
    slice_codes: np.ndarray,
    *,
    k: int = 100,
    slice_pairs: Iterable[Sequence[int]] | None = None,
    random_seed: int = 666,
    margin: float = 1.0,
    negative_min_gap_fraction: float = 0.20,
    negative_max_gap_fraction: float = 1.00,
) -> MNNTriplets:
    """Exclude mutual nearest neighbors from the negative pool."""
    embedding = np.ascontiguousarray(embedding, dtype=np.float32)
    slice_codes = np.asarray(slice_codes, dtype=np.int64)
    if embedding.ndim != 2 or embedding.shape[0] != slice_codes.size:
        raise ValueError("embedding/slice_codes shape mismatch")
    if not np.isfinite(embedding).all():
        raise ValueError("embedding contains NaN/Inf")
    if float(margin) <= 0:
        raise ValueError("margin must be positive")
    if float(negative_min_gap_fraction) < 0:
        raise ValueError("negative_min_gap_fraction must be nonnegative")
    if float(negative_max_gap_fraction) <= float(negative_min_gap_fraction):
        raise ValueError("negative_max_gap_fraction must exceed negative_min_gap_fraction")

    unique_slices = np.unique(slice_codes)
    if not np.array_equal(unique_slices, np.arange(unique_slices.size)):
        raise ValueError("slice_codes must be consecutive and zero-based")
    pairs = _slice_pairs(unique_slices.size, slice_pairs)
    rng = np.random.default_rng(int(random_seed))
    all_anchor: list[int] = []
    all_positive: list[int] = []
    all_negative: list[int] = []

    by_slice = {
        code: np.flatnonzero(slice_codes == code).astype(np.int64, copy=False)
        for code in unique_slices
    }
    for left_code, right_code in pairs:
        left_global = by_slice[left_code]
        right_global = by_slice[right_code]
        (
            mutual,
            left_distance,
            left_to_right,
            right_distance,
            right_to_left,
        ) = _mutual_pair_data(
            embedding[left_global],
            embedding[right_global],
            left_global,
            right_global,
            k,
        )
        partners: dict[int, list[int]] = {}
        for left, right in mutual:
            partners.setdefault(left, []).append(right)
            partners.setdefault(right, []).append(left)

        for anchor in sorted(partners):
            candidates = np.asarray(sorted(set(partners[anchor])), dtype=np.int64)
            delta = embedding[candidates] - embedding[anchor]
            distance = np.einsum("ij,ij->i", delta, delta, dtype=np.float32)
            order = np.lexsort((candidates, distance))
            positive = int(candidates[order[0]])
            anchor_code = int(slice_codes[anchor])
            positive_code = int(slice_codes[positive])
            if anchor_code == int(left_code):
                local_anchor = int(np.searchsorted(left_global, anchor))
                knn_candidates = right_global[left_to_right[local_anchor]]
                knn_distances = left_distance[local_anchor]
            elif anchor_code == int(right_code):
                local_anchor = int(np.searchsorted(right_global, anchor))
                knn_candidates = left_global[right_to_left[local_anchor]]
                knn_distances = right_distance[local_anchor]
            else:
                raise RuntimeError("MNN anchor does not belong to the slice pair")
            if np.any(slice_codes[knn_candidates] != positive_code):
                raise RuntimeError("Directed-kNN candidates are in the wrong slice")
            positive_position = np.flatnonzero(knn_candidates == positive)
            if positive_position.size != 1:
                raise RuntimeError("Chosen MNN positive is absent from directed kNN")
            positive_distance = float(knn_distances[int(positive_position[0])])
            negative = _choose_negative(
                anchor=int(anchor),
                positive=positive,
                positive_distance=positive_distance,
                mutual_partners=candidates,
                knn_candidates=knn_candidates,
                knn_distances=knn_distances,
                target_pool=by_slice[positive_code],
                embedding=embedding,
                margin=float(margin),
                min_gap_fraction=float(negative_min_gap_fraction),
                max_gap_fraction=float(negative_max_gap_fraction),
                rng=rng,
            )
            if int(slice_codes[negative]) != positive_code:
                raise RuntimeError("Negative is not in the positive's slice")
            if np.any(candidates == negative):
                raise RuntimeError("An MNN partner was selected as a negative")
            all_anchor.append(int(anchor))
            all_positive.append(positive)
            all_negative.append(negative)

    if not all_anchor:
        raise RuntimeError("No cross-slice mutual-nearest-neighbour anchors were found")
    return MNNTriplets(
        anchor=np.asarray(all_anchor, dtype=np.int64),
        positive=np.asarray(all_positive, dtype=np.int64),
        negative=np.asarray(all_negative, dtype=np.int64),
    )


def exact_mnn_aware_triplets(
    embedding: np.ndarray,
    slice_codes: np.ndarray,
    config: dict,
    refresh_number: int,
) -> MNNTriplets:
    """Exact MNN triplets whose negatives exclude the anchor's MNN partners."""
    return build_mnn_aware_triplets(
        embedding,
        slice_codes,
        k=int(config["mnn_k"]),
        slice_pairs=config.get("mnn_slice_pairs"),
        random_seed=int(config["mnn_random_seed"]) + int(refresh_number),
        margin=float(config["mnn_margin"]),
        negative_min_gap_fraction=float(config.get("mnn_negative_min_gap_fraction", 0.20)),
        negative_max_gap_fraction=float(config.get("mnn_negative_max_gap_fraction", 1.00)),
    )


def _keys_present(sorted_keys: np.ndarray, query_keys: np.ndarray) -> np.ndarray:
    query_keys = np.asarray(query_keys, dtype=np.int64)
    positions = np.searchsorted(sorted_keys, query_keys)
    result = positions < sorted_keys.size
    if np.any(result):
        chosen = np.flatnonzero(result)
        result[chosen] = sorted_keys[positions[chosen]] == query_keys[chosen]
    return result


def _sample_knn_rows(
    *,
    embedding: np.ndarray,
    source_global: np.ndarray,
    target_global: np.ndarray,
    anchor_local: np.ndarray,
    positive_local: np.ndarray,
    positive_distance: np.ndarray,
    knn_indices: np.ndarray,
    knn_distances: np.ndarray,
    mutual_key: np.ndarray,
    n_right: int,
    left_to_right: bool,
    margin: float,
    min_gap_fraction: float,
    max_gap_fraction: float,
    rng: np.random.Generator,
    chunk_size: int,
) -> np.ndarray:
    anchor_local = np.asarray(anchor_local, dtype=np.int64)
    positive_local = np.asarray(positive_local, dtype=np.int64)
    positive_distance = np.asarray(positive_distance, dtype=np.float32)
    negative_global = np.empty(anchor_local.size, dtype=np.int64)
    used_chunk = max(int(chunk_size), 1)

    for start in range(0, anchor_local.size, used_chunk):
        stop = min(start + used_chunk, anchor_local.size)
        local_anchor = anchor_local[start:stop]
        local_positive = positive_local[start:stop]
        candidates = np.asarray(knn_indices[local_anchor], dtype=np.int64)
        distances = np.asarray(knn_distances[local_anchor], dtype=np.float32)
        if left_to_right:
            keys = local_anchor[:, None] * int(n_right) + candidates
        else:
            keys = candidates * int(n_right) + local_anchor[:, None]
        is_mutual = _keys_present(mutual_key, keys.reshape(-1)).reshape(keys.shape)
        allowed = (~is_mutual) & (candidates != local_positive[:, None])
        lower = positive_distance[start:stop] + np.float32(min_gap_fraction * margin)
        upper = positive_distance[start:stop] + np.float32(max_gap_fraction * margin)
        scores = rng.random(candidates.shape).astype(np.float32)

        chosen_column = np.full(stop - start, -1, dtype=np.int64)
        primary = allowed & (distances >= lower[:, None]) & (distances < upper[:, None])
        has_primary = np.any(primary, axis=1)
        if np.any(has_primary):
            rows = np.flatnonzero(has_primary)
            chosen_column[rows] = np.argmax(np.where(primary[rows], scores[rows], -1.0), axis=1)

        thresholded = allowed & (distances >= lower[:, None])
        needs_thresholded = (chosen_column < 0) & np.any(thresholded, axis=1)
        if np.any(needs_thresholded):
            rows = np.flatnonzero(needs_thresholded)
            chosen_column[rows] = np.argmax(np.where(thresholded[rows], scores[rows], -1.0), axis=1)

        selected = chosen_column >= 0
        if np.any(selected):
            rows = np.flatnonzero(selected)
            columns = chosen_column[rows]
            negative_global[start + rows] = target_global[candidates[rows, columns]]

        for row in np.flatnonzero(~selected):
            anchor_value = int(local_anchor[row])
            positive_value = int(local_positive[row])
            sampled = rng.integers(
                0, target_global.size, size=_FALLBACK_SAMPLE_SIZE, dtype=np.int64
            )
            if left_to_right:
                sampled_keys = anchor_value * int(n_right) + sampled
            else:
                sampled_keys = sampled * int(n_right) + anchor_value
            allowed_sample = (~_keys_present(mutual_key, sampled_keys)) & (
                sampled != positive_value
            )
            valid_columns = np.flatnonzero(allowed_sample)
            if valid_columns.size == 0:
                begin = int(rng.integers(0, target_global.size))
                sampled = (
                    begin + np.arange(min(target_global.size, _FALLBACK_SCAN_SIZE), dtype=np.int64)
                ) % target_global.size
                if left_to_right:
                    sampled_keys = anchor_value * int(n_right) + sampled
                else:
                    sampled_keys = sampled * int(n_right) + anchor_value
                allowed_sample = (~_keys_present(mutual_key, sampled_keys)) & (
                    sampled != positive_value
                )
                valid_columns = np.flatnonzero(allowed_sample)
                if valid_columns.size == 0:
                    raise RuntimeError("No non-MNN target-slice negative found")

            source_index = int(source_global[anchor_value])
            sampled_global = target_global[sampled[valid_columns]]
            delta = embedding[sampled_global] - embedding[source_index]
            sampled_distance = np.sqrt(
                np.einsum("ij,ij->i", delta, delta, dtype=np.float32)
            ).astype(np.float32, copy=False)
            reaches_gap = sampled_distance >= lower[row]
            if np.any(reaches_gap):
                eligible = np.flatnonzero(reaches_gap)
                active = eligible[sampled_distance[eligible] < upper[row]]
                pool = active if active.size else eligible
                chosen = int(pool[rng.integers(0, pool.size)])
            else:
                order = np.lexsort((sampled_global, -sampled_distance))
                chosen = int(order[0])
            negative_global[start + row] = int(sampled_global[chosen])

    return negative_global


def approximate_mnn_aware_triplets(
    embedding: np.ndarray,
    slice_codes: np.ndarray,
    config: dict,
    refresh_number: int,
) -> MNNTriplets:
    """Approximate MNN-aware triplets for large datasets."""
    embedding = np.ascontiguousarray(embedding, dtype=np.float32)
    slice_codes = np.asarray(slice_codes, dtype=np.int64)
    configured_pairs = config.get("mnn_slice_pairs")
    if configured_pairs is None:
        pairs = list(itertools.combinations(range(len(config["slices"])), 2))
    else:
        pairs = [(int(left), int(right)) for left, right in configured_pairs]

    k = int(config["mnn_k"])
    margin = float(config["mnn_margin"])
    min_gap = float(config.get("mnn_negative_min_gap_fraction", 0.20))
    max_gap = float(config.get("mnn_negative_max_gap_fraction", 1.00))
    base_seed = int(config["mnn_random_seed"]) + int(refresh_number) * _REFRESH_SEED_STRIDE
    selection_chunk = _NEGATIVE_SELECTION_CHUNK
    distance_chunk = _DISTANCE_CHUNK
    mnn_num_threads = int(config.get("mnn_num_threads", -1))
    all_anchor = []
    all_positive = []
    all_negative = []

    for pair_number, (left_code, right_code) in enumerate(pairs):
        left_global = np.flatnonzero(slice_codes == left_code).astype(np.int64)
        right_global = np.flatnonzero(slice_codes == right_code).astype(np.int64)
        pair_seed = base_seed + pair_number * _PAIR_SEED_STRIDE
        left_to_right, left_distance = _pynndescent_query(
            embedding[left_global],
            embedding[right_global],
            k,
            pair_seed,
            mnn_num_threads,
        )
        right_to_left, right_distance = _pynndescent_query(
            embedding[right_global],
            embedding[left_global],
            k,
            pair_seed + _REVERSE_QUERY_SEED_OFFSET,
            mnn_num_threads,
        )
        n_right = int(right_global.size)
        forward_key = np.repeat(
            np.arange(left_global.size, dtype=np.int64),
            left_to_right.shape[1],
        ) * n_right + left_to_right.reshape(-1)
        reverse_key = right_to_left.reshape(-1) * n_right + np.repeat(
            np.arange(right_global.size, dtype=np.int64),
            right_to_left.shape[1],
        )
        mutual_key = np.intersect1d(forward_key, reverse_key, assume_unique=False)
        del forward_key, reverse_key
        if mutual_key.size == 0:
            raise RuntimeError(
                f"Approximate MNN search found no pair for {left_code}->{right_code}"
            )
        left_local = mutual_key // n_right
        right_local = mutual_key % n_right
        pair_squared = np.empty(mutual_key.size, dtype=np.float32)
        used_distance_chunk = max(distance_chunk, 1)
        for start in range(0, mutual_key.size, used_distance_chunk):
            stop = min(start + used_distance_chunk, mutual_key.size)
            delta = (
                embedding[left_global[left_local[start:stop]]]
                - embedding[right_global[right_local[start:stop]]]
            )
            pair_squared[start:stop] = np.einsum("ij,ij->i", delta, delta, dtype=np.float32)

        # Break nearest-neighbor ties by the global row index.
        left_order = np.lexsort((right_local, pair_squared, left_local))
        left_first = left_order[np.unique(left_local[left_order], return_index=True)[1]]
        right_order = np.lexsort((left_local, pair_squared, right_local))
        right_first = right_order[np.unique(right_local[right_order], return_index=True)[1]]
        left_anchor_local = left_local[left_first]
        left_positive_local = right_local[left_first]
        right_anchor_local = right_local[right_first]
        right_positive_local = left_local[right_first]
        left_positive_distance = np.sqrt(pair_squared[left_first]).astype(np.float32)
        right_positive_distance = np.sqrt(pair_squared[right_first]).astype(np.float32)

        rng = np.random.default_rng(pair_seed)
        left_negative = _sample_knn_rows(
            embedding=embedding,
            source_global=left_global,
            target_global=right_global,
            anchor_local=left_anchor_local,
            positive_local=left_positive_local,
            positive_distance=left_positive_distance,
            knn_indices=left_to_right,
            knn_distances=left_distance,
            mutual_key=mutual_key,
            n_right=n_right,
            left_to_right=True,
            margin=margin,
            min_gap_fraction=min_gap,
            max_gap_fraction=max_gap,
            rng=rng,
            chunk_size=selection_chunk,
        )
        right_negative = _sample_knn_rows(
            embedding=embedding,
            source_global=right_global,
            target_global=left_global,
            anchor_local=right_anchor_local,
            positive_local=right_positive_local,
            positive_distance=right_positive_distance,
            knn_indices=right_to_left,
            knn_distances=right_distance,
            mutual_key=mutual_key,
            n_right=n_right,
            left_to_right=False,
            margin=margin,
            min_gap_fraction=min_gap,
            max_gap_fraction=max_gap,
            rng=rng,
            chunk_size=selection_chunk,
        )

        anchors = np.concatenate(
            [
                left_global[left_anchor_local],
                right_global[right_anchor_local],
            ]
        ).astype(np.int64, copy=False)
        positives = np.concatenate(
            [
                right_global[left_positive_local],
                left_global[right_positive_local],
            ]
        ).astype(np.int64, copy=False)
        negatives = np.concatenate(
            [
                left_negative,
                right_negative,
            ]
        ).astype(np.int64, copy=False)
        if not np.all(slice_codes[negatives] == slice_codes[positives]):
            raise RuntimeError("A negative is not in its positive's slice")

        all_anchor.append(anchors)
        all_positive.append(positives)
        all_negative.append(negatives)
        del (
            left_to_right,
            right_to_left,
            left_distance,
            right_distance,
            mutual_key,
            left_local,
            right_local,
            pair_squared,
        )
        gc.collect()

    if not all_anchor:
        raise RuntimeError("No MNN slice pair was configured")
    return MNNTriplets(
        np.concatenate(all_anchor).astype(np.int64, copy=False),
        np.concatenate(all_positive).astype(np.int64, copy=False),
        np.concatenate(all_negative).astype(np.int64, copy=False),
    )
