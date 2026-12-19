from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

from .preprocessing import ALL_DLPFC_SLICES
from .utils import slice_names

logger = logging.getLogger(__name__)


# Keep domain colors consistent across DLPFC figures.
_DLPFC_COLORS = (
    "#3377AA",
    "#F47D34",
    "#489D47",
    "#CA3535",
    "#876AAF",
    "#855853",
    "#CA78B1",
    "#25567a",
    "#b05a25",
    "#347133",
    "#912626",
    "#614c7e",
)
_DONORS = [ALL_DLPFC_SLICES[i : i + 4] for i in range(0, 12, 4)]


def _dlpfc_style(slices):
    if not set(slices).issubset(ALL_DLPFC_SLICES):
        return None, None
    for index, donor in enumerate(_DONORS, start=1):
        if set(slices).issubset(donor):
            return f"DLPFC · Donor {index}", [_DLPFC_COLORS[donor.index(s)] for s in slices]
    title = "DLPFC · All 12 slices" if len(slices) == 12 else "DLPFC"
    return title, [_DLPFC_COLORS[ALL_DLPFC_SLICES.index(s)] for s in slices]


def _natural_key(value):
    try:
        return (0, float(value))
    except ValueError:
        return (1, value)


def plot_results(config: dict, result_dir: Path, representation: str) -> dict:
    """Save spatial-domain maps and UMAPs coloured by domain and by slice."""
    import math

    import matplotlib.pyplot as plt
    import umap
    from matplotlib.colors import ListedColormap

    embedding = np.asarray(np.load(result_dir / f"{representation}_embedding.npy"), np.float32)
    final_labels_for_plot = np.asarray(np.load(result_dir / "domain_clusters.npy")).astype(str)
    spatial_for_plot = np.asarray(np.load(result_dir / "spatial.npy"), dtype=np.float32)
    configured_slices = [str(value) for value in config["slices"]]
    slice_names_for_plot = slice_names(np.load(result_dir / "slice_labels.npy"), configured_slices)

    n_obs = embedding.shape[0]
    dlpfc_title, slice_colors = _dlpfc_style(configured_slices)
    run_id = str(config.get("run_name", "")).split("__run_")[0]
    short_name = run_id.partition("_")[2].replace("_", " ")
    plot_title = dlpfc_title or config.get("dataset_name") or short_name or "INTARSIA"
    if not (
        final_labels_for_plot.shape == (n_obs,)
        and spatial_for_plot.shape == (n_obs, 2)
        and slice_names_for_plot.shape == (n_obs,)
    ):
        raise RuntimeError(
            "Embedding, clusters, spatial coordinates and slice labels are not row-aligned."
        )

    cluster_levels = sorted(np.unique(final_labels_for_plot).tolist(), key=_natural_key)
    cluster_to_code = {label: index for index, label in enumerate(cluster_levels)}
    cluster_codes = np.asarray(
        [cluster_to_code[label] for label in final_labels_for_plot], dtype=int
    )
    if dlpfc_title and len(cluster_levels) <= 7:
        cluster_colors = _DLPFC_COLORS[: len(cluster_levels)]
    else:
        base = plt.get_cmap("tab20" if len(cluster_levels) <= 20 else "turbo")
        cluster_colors = [
            base(i / max(1, len(cluster_levels) - 1)) for i in range(len(cluster_levels))
        ]
    cluster_cmap = ListedColormap(cluster_colors)

    n_slices = len(configured_slices)
    ncols = min(4, n_slices)
    nrows = int(math.ceil(n_slices / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.2 * ncols, 4.0 * nrows), squeeze=False)
    point_size = 20.0 if n_obs < 10000 else (8.0 if n_obs < 30000 else 4.0)
    for axis, slice_id in zip(axes.flat, configured_slices):
        choose = slice_names_for_plot == slice_id
        axis.scatter(
            spatial_for_plot[choose, 0],
            spatial_for_plot[choose, 1],
            c=cluster_codes[choose],
            cmap=cluster_cmap,
            vmin=-0.5,
            vmax=len(cluster_levels) - 0.5,
            s=point_size,
            linewidths=0,
            rasterized=True,
        )
        axis.set_title(f"{slice_id} (n={int(choose.sum()):,})")
        axis.set_aspect("equal", adjustable="datalim")
        axis.invert_yaxis()
        axis.set_xticks([])
        axis.set_yticks([])
    for axis in axes.flat[n_slices:]:
        axis.axis("off")
    fig.suptitle(f"{plot_title} · Spatial domains", y=1.01)
    fig.tight_layout()
    spatial_figure_path = result_dir / "spatial_domains.png"
    fig.savefig(spatial_figure_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.show()

    umap_path = result_dir / "umap_2d.npy"
    umap_parameters = {
        "n_components": 2,
        "n_neighbors": 15,
        "min_dist": 0.3,
        "metric": "euclidean",
        "random_state": 42,
        "transform_seed": 42,
        "low_memory": True,
        "n_jobs": 1,
    }
    umap_2d = np.asarray(umap.UMAP(**umap_parameters).fit_transform(embedding), dtype=np.float32)
    np.save(umap_path, umap_2d)

    umap_size = float(np.clip(110000 / n_obs, 1.5, 10.0))
    if dlpfc_title:
        umap_size = max(3.2, umap_size)
    if slice_colors is None:
        base = plt.get_cmap("tab20")
        slice_colors = [base(i / max(1, n_slices - 1)) for i in range(n_slices)]
    slice_to_code = {label: index for index, label in enumerate(configured_slices)}
    slice_codes = np.asarray([slice_to_code[label] for label in slice_names_for_plot], dtype=int)

    def draw_umap(key, title, legend, levels, colors, codes):
        fig, axis = plt.subplots(figsize=(7.8, 6.0))
        axis.scatter(
            umap_2d[:, 0],
            umap_2d[:, 1],
            c=codes,
            cmap=ListedColormap(colors),
            vmin=-0.5,
            vmax=len(levels) - 0.5,
            s=umap_size,
            alpha=0.90,
            linewidths=0,
            rasterized=True,
        )
        axis.set_aspect("equal", adjustable="box")
        axis.margins(0.035)
        axis.set_axis_off()
        axis.set_title(f"{plot_title} · UMAP by {title}", fontsize=13, pad=10)
        if key == "slice" or len(levels) <= 20:
            handles = [
                plt.Line2D(
                    [],
                    [],
                    marker="o",
                    linestyle="",
                    markersize=7,
                    markerfacecolor=color,
                    markeredgecolor="none",
                    label=label,
                )
                for label, color in zip(levels, colors)
            ]
            axis.legend(
                handles=handles,
                title=legend,
                bbox_to_anchor=(1.02, 0.5),
                loc="center left",
                frameon=False,
                handlelength=1,
                handletextpad=0.55,
                labelspacing=0.6,
                fontsize=10,
                title_fontsize=11,
                ncol=max(1, math.ceil(len(levels) / 16)),
            )
        fig.subplots_adjust(left=0.025, right=0.815, bottom=0.025, top=0.91)
        path = result_dir / f"umap_by_{key}.png"
        fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
        plt.show()
        return path

    umap_cluster_figure_path = draw_umap(
        "domain", "domain", "Domain", cluster_levels, cluster_colors, cluster_codes
    )
    umap_slice_figure_path = draw_umap(
        "slice", "slice", "Slice", configured_slices, slice_colors, slice_codes
    )

    logger.info("Figures saved to %s", result_dir)
    return {
        "spatial_domain_figure": str(spatial_figure_path),
        "umap_coordinates": str(umap_path),
        "umap_domain_figure": str(umap_cluster_figure_path),
        "umap_slice_figure": str(umap_slice_figure_path),
    }
