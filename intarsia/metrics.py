from __future__ import annotations

import logging
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    adjusted_rand_score,
    normalized_mutual_info_score,
    pairwise_distances,
)

from .utils import slice_names

logger = logging.getLogger(__name__)


# The voting window includes the spot and its six nearest neighbors.
_REFINE_WINDOW = 7
_REFINE_VOTES = 3

LISI_PERPLEXITY = 30


def configure_r_environment(env_root: Path) -> None:
    os.environ["R_HOME"] = str(env_root / "lib/R")
    os.environ["PATH"] = str(env_root / "bin") + os.pathsep + os.environ.get("PATH", "")


def mclust_eee(embedding: np.ndarray, n_clusters: int, seed: int) -> np.ndarray:
    """Fit Mclust (EEE) after seeding R with ``seed``."""
    import rpy2.robjects as robjects
    import rpy2.robjects.numpy2ri

    rpy2.robjects.numpy2ri.activate()
    robjects.r("suppressPackageStartupMessages(library(mclust))")
    robjects.r["set.seed"](int(seed))
    result = robjects.r["Mclust"](
        rpy2.robjects.numpy2ri.numpy2rpy(embedding), int(n_clusters), "EEE", verbose=False
    )
    return np.asarray(result[-2], dtype=np.int64)


def mclust_eee_fixed_seed(embedding: np.ndarray, clusters: int) -> np.ndarray:
    """Fit Mclust (EEE) inside an R function seeded with 12345."""
    from rpy2 import robjects as ro
    from rpy2.robjects import default_converter, numpy2ri
    from rpy2.robjects.conversion import localconverter

    ro.r("suppressPackageStartupMessages(library(mclust))")
    fn = ro.r("""
        function(x, g) {
          set.seed(12345)
          fit <- Mclust(x, G=as.integer(g), modelNames='EEE', verbose=FALSE)
          if (is.null(fit) || is.null(fit$classification)) stop('Mclust EEE failed')
          as.integer(fit$classification)
        }
        """)
    x = np.ascontiguousarray(embedding, dtype=np.float32)
    with localconverter(default_converter + numpy2ri.converter):
        return np.asarray(fn(x, int(clusters)), dtype=np.int32).reshape(-1)


def spatial_refine(
    labels: np.ndarray, spatial: np.ndarray, slice_labels: np.ndarray, slices: list
) -> tuple[np.ndarray, list[dict]]:
    """Refine Visium labels by a local vote as in SpaGCN."""
    labels = np.asarray(labels).astype(str)
    refined = labels.copy()
    rows = []
    for slice_id in map(str, slices):
        choose = slice_labels == slice_id
        local = labels[choose]
        distances = pairwise_distances(spatial[choose], metric="euclidean")
        local_refined = local.copy()
        take = min(_REFINE_WINDOW, len(local))
        for row in range(len(local)):
            nearest = np.argsort(distances[row], kind="stable")[:take]
            values, counts = np.unique(local[nearest], return_counts=True)
            by_label = dict(zip(values.tolist(), counts.tolist()))
            majority = int(np.argmax(counts))
            if by_label.get(local[row], 0) < _REFINE_VOTES and counts[majority] > _REFINE_VOTES:
                local_refined[row] = values[majority]
        refined[np.flatnonzero(choose)] = local_refined
        changed = local != local_refined
        rows.append(
            {
                "slice": slice_id,
                "n_spots": int(choose.sum()),
                "changed_spots": int(changed.sum()),
                "changed_fraction": float(changed.mean()),
            }
        )
        del distances
    return refined, rows


def cluster_results(
    config: dict,
    result_dir: Path,
    env_root: Path,
    *,
    representation: str,
    clustering: str,
    refinement: bool,
) -> dict:
    """Cluster the saved embedding and write ``domain_clusters.npy``."""
    embedding_path = result_dir / f"{representation}_embedding.npy"
    embedding = np.asarray(np.load(embedding_path), dtype=np.float32)
    configure_r_environment(env_root)
    count = int(config["num_clusters"])
    if clustering == "mclust_fixed_seed":
        raw_labels = mclust_eee_fixed_seed(embedding, count)
    else:
        seed = int(config["seed"])
        raw_labels = mclust_eee(embedding, count, seed)
    if raw_labels.shape != (len(embedding),):
        raise RuntimeError(f"Unexpected Mclust label shape: {raw_labels.shape}")
    if representation == "encoder":
        observed = len(np.unique(raw_labels))
        if observed != count:
            raise RuntimeError(f"Mclust returned {observed} clusters; requested {count}")
        final_labels = raw_labels.astype(str)
    elif refinement:
        np.save(result_dir / "mclust_clusters.npy", raw_labels)
        spatial = np.load(result_dir / "spatial.npy")
        slice_labels = slice_names(np.load(result_dir / "slice_labels.npy"), config["slices"])
        final_labels, rows = spatial_refine(raw_labels, spatial, slice_labels, config["slices"])
        pd.DataFrame(rows).to_csv(result_dir / "refinement_summary.csv", index=False)
    else:
        final_labels = raw_labels
    cluster_path = result_dir / "domain_clusters.npy"
    np.save(cluster_path, final_labels)

    logger.info("Domain labels: %s", cluster_path)
    return {"embedding_path": str(embedding_path), "cluster_path": str(cluster_path)}


def _valid_metric_text(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values).astype(str)
    lowered = np.char.lower(np.char.strip(values))
    return ~np.isin(
        lowered,
        ["", "nan", "none", "na", "n/a", "null", "unknown", "unassigned", "unlabeled"],
    )


def _ground_truth(result: dict, n_obs: int) -> np.ndarray | None:
    truth = result["data"].get("ground_truth")
    if truth is None:
        return None
    labels = np.asarray(truth).reshape(-1).astype(str)
    if labels.shape != (n_obs,):
        raise ValueError("Annotation and embedding rows do not match")
    return labels if _valid_metric_text(labels).sum() >= 2 else None


def evaluate_results(
    config: dict,
    result_dir: Path,
    result: dict,
    representation: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute mean per-slice ARI and NMI, and median cLISI and iLISI."""
    import harmonypy as hm

    embedding = np.asarray(np.load(result_dir / f"{representation}_embedding.npy"), np.float32)
    clusters = np.asarray(np.load(result_dir / "domain_clusters.npy")).reshape(-1).astype(str)
    batches = slice_names(np.load(result_dir / "slice_labels.npy"), config["slices"])
    n_obs = len(embedding)
    if clusters.shape != (n_obs,) or batches.shape != (n_obs,):
        raise RuntimeError("Embedding, cluster and slice arrays are not row-aligned.")

    truth = _ground_truth(result, n_obs)
    valid = (
        np.isfinite(embedding).all(axis=1)
        & _valid_metric_text(clusters)
        & _valid_metric_text(batches)
    )
    integration_rows = np.flatnonzero(valid)
    if len(integration_rows) < 3:
        raise RuntimeError("Fewer than three valid observations for integration metrics.")

    x_integration = embedding[integration_rows]
    cluster_integration = clusters[integration_rows]
    batch_integration = batches[integration_rows]
    truth_rows = np.asarray([], dtype=np.int64)
    if truth is not None:
        truth_rows = np.flatnonzero(valid & _valid_metric_text(truth))

    mean_ari = mean_nmi = clisi = np.nan
    per_slice_rows = []
    slice_aris = []
    slice_nmis = []

    if len(truth_rows) >= 2:
        x_truth = embedding[truth_rows]
        cluster_truth = clusters[truth_rows]
        batch_truth = batches[truth_rows]
        truth_values = truth[truth_rows]
        for slice_id in map(str, config["slices"]):
            choose = batch_truth == slice_id
            if int(choose.sum()) >= 2:
                slice_ari = float(adjusted_rand_score(truth_values[choose], cluster_truth[choose]))
                slice_nmi = float(
                    normalized_mutual_info_score(truth_values[choose], cluster_truth[choose])
                )
                slice_aris.append(slice_ari)
                slice_nmis.append(slice_nmi)
            else:
                slice_ari = slice_nmi = np.nan
            per_slice_rows.append(
                {
                    "slice": slice_id,
                    "n_obs": int(np.sum(batches == slice_id)),
                    "n_obs_with_truth": int(choose.sum()),
                    "ARI": slice_ari,
                    "NMI": slice_nmi,
                }
            )
        if slice_aris:
            mean_ari = float(np.mean(slice_aris))
            mean_nmi = float(np.mean(slice_nmis))
        if len(truth_rows) >= LISI_PERPLEXITY * 3:
            truth_lisi = hm.compute_lisi(
                np.asarray(x_truth, dtype=np.float32),
                pd.DataFrame({"label": truth_values}),
                ["label"],
                perplexity=LISI_PERPLEXITY,
            )
            clisi = float(np.nanmedian(truth_lisi[:, 0]))
    else:
        for slice_id in map(str, config["slices"]):
            per_slice_rows.append(
                {
                    "slice": slice_id,
                    "n_obs": int(np.sum(batches == slice_id)),
                    "n_obs_with_truth": 0,
                    "ARI": np.nan,
                    "NMI": np.nan,
                }
            )

    per_slice_rows.append(
        {
            "slice": "mean",
            "n_obs": int(sum(row["n_obs"] for row in per_slice_rows)),
            "n_obs_with_truth": int(sum(row["n_obs_with_truth"] for row in per_slice_rows)),
            "ARI": mean_ari,
            "NMI": mean_nmi,
        }
    )

    ilisi = np.nan
    if len(integration_rows) >= LISI_PERPLEXITY * 3 and len(np.unique(batch_integration)) >= 2:
        batch_lisi = hm.compute_lisi(
            np.asarray(x_integration, dtype=np.float32),
            pd.DataFrame({"batch": batch_integration}),
            ["batch"],
            perplexity=LISI_PERPLEXITY,
        )
        ilisi = float(np.nanmedian(batch_lisi[:, 0]))

    summary = pd.DataFrame(
        [
            {
                "representation": representation,
                "ARI": mean_ari,
                "NMI": mean_nmi,
                "cLISI": clisi,
                "iLISI": ilisi,
                "n_obs": int(n_obs),
                "n_obs_with_truth": int(len(truth_rows)),
                "n_slices": int(len(np.unique(batch_integration))),
                "n_clusters": int(len(np.unique(cluster_integration))),
            }
        ]
    )
    per_slice = pd.DataFrame(per_slice_rows)

    summary_path = result_dir / "metrics_summary.csv"
    per_slice_path = result_dir / "metrics_by_slice.csv"
    summary.to_csv(summary_path, index=False, encoding="utf-8-sig")
    per_slice.to_csv(per_slice_path, index=False, encoding="utf-8-sig")
    logger.info("Metrics: %s", summary_path)
    return summary, per_slice
