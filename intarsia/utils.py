from __future__ import annotations

import logging
import os
import random
import sys
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np
    import torch


ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "intarsia"
_THREAD_GUARD = None
logger = logging.getLogger("intarsia")


def configure_environment() -> None:
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    for name in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "LOKY_MAX_CPU_COUNT",
    ):
        os.environ[name] = "1"


configure_environment()


def reset_seeds(seed: int) -> None:
    import numpy as np
    import torch

    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)


def set_seed(seed: int) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    reset_seeds(seed)


def choose_device(value: str) -> torch.device:
    import torch

    if value == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(value)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    return device


def initialize_runtime(seed: int) -> None:
    """Pin numerical libraries to one thread and seed every generator."""
    global _THREAD_GUARD
    configure_environment()
    import torch
    from threadpoolctl import threadpool_limits

    if _THREAD_GUARD is None:
        _THREAD_GUARD = threadpool_limits(limits=1)
    torch.set_num_threads(1)
    reset_seeds(seed)


def loaded_package_paths() -> dict[str, str]:
    paths = {}
    for name, module in list(sys.modules.items()):
        if name != "intarsia" and not name.startswith("intarsia."):
            continue
        filename = getattr(module, "__file__", None)
        if filename:
            path = Path(filename).resolve()
            if not path.is_relative_to(PACKAGE):
                raise RuntimeError(f"Conflicting module {name}: {path}. Restart the kernel.")
            paths[name] = str(path)
    return paths


def configure_logging(level: int | str = "INFO") -> None:
    """Set the logging level for INTARSIA."""
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(logging.Formatter("%(message)s"))
    logger.handlers[:] = [handler]
    logger.setLevel(level)
    logger.propagate = False


def slice_names(codes: np.ndarray, slices: list) -> np.ndarray:
    """Map integer slice codes to the configured slice names."""
    import numpy as np

    codes = np.asarray(codes).reshape(-1).astype(str).astype(int)
    return np.asarray([str(value) for value in slices], dtype=str)[codes]


CONFIG_FILE = ROOT / "config.yaml"
RUN_OPTION_KEYS = (
    "adapter",
    "representation",
    "refinement",
    "clustering",
)


REQUIRED_PARAMETERS = {
    "coefficient_reconstruction",
    "decoder_heads",
    "decoder_hidden",
    "device",
    "drop_feature_rate_1",
    "drop_feature_rate_2",
    "epochs",
    "gat_heads",
    "gat_hidden",
    "gene_weight",
    "intra_enabled",
    "intra_warmup_epochs",
    "learning_rate",
    "mnn_enabled",
    "mnn_k",
    "mnn_margin",
    "mnn_pretrain_epochs",
    "mnn_refresh_interval",
    "mnn_triplet_weight",
    "negative_random_seed",
    "num_clusters",
    "num_hidden",
    "num_proj_hidden",
    "pca_components",
    "pca_random_state",
    "prior_mix_gamma",
    "prior_temperature",
    "run_name",
    "seed",
    "slice_embedding_dim",
    "slices",
    "tau",
    "uni_weight",
    "weight_decay",
}

OPTIONAL_PARAMETERS = {
    "activation_checkpointing",
    "data_root",
    "dataset_name",
    "dataset_path",
    "expression_layer",
    "forward_seed_base",
    "ground_truth_field",
    "hvg",
    "knn",
    "mnn_negative_max_gap_fraction",
    "mnn_negative_min_gap_fraction",
    "mnn_num_threads",
    "mnn_random_seed",
    "mnn_slice_pairs",
    "prepared_path",
    "print_every",
    "slice_files",
    "uni_barcode_filename",
    "uni_embedding_filename",
    "view_seed_base",
}


def _read_yaml(path: Path):
    import yaml

    class UniqueKeyLoader(yaml.SafeLoader):
        pass

    def unique_mapping(loader, node, deep=False):
        mapping = {}
        for key_node, value_node in node.value:
            key = loader.construct_object(key_node, deep=deep)
            if key in mapping:
                raise ValueError(f"Duplicate YAML key {key!r} in {path}")
            mapping[key] = loader.construct_object(value_node, deep=deep)
        return mapping

    UniqueKeyLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, unique_mapping)
    with Path(path).open(encoding="utf-8") as handle:
        return yaml.load(handle, Loader=UniqueKeyLoader)


def _read_config(path):
    source = Path(path) if path is not None else CONFIG_FILE
    if source.is_dir():
        source = source / CONFIG_FILE.name
    entries = _read_yaml(source)
    if not isinstance(entries, dict):
        raise ValueError(f"Expected a mapping in {source}")
    root = source.resolve().parent / Path(entries.pop("data_dir")).expanduser()
    defaults = entries.pop("defaults")
    if not isinstance(defaults, dict) or not all(isinstance(v, dict) for v in entries.values()):
        raise ValueError(f"Expected defaults and named experiments in {source}")
    return root, defaults, entries


def list_experiments(config_dir: str | Path | None = None) -> list[str]:
    _, _, experiments = _read_config(config_dir)
    return sorted(experiments)


def _resolve_config(experiment, path):
    root, defaults, entries = _read_config(path)
    if experiment not in entries:
        raise KeyError(f"Unknown experiment {experiment!r}. Choose from {sorted(entries)}")
    params = {"run_name": experiment, **defaults, **entries[experiment]}
    options = {key: params.pop(key) for key in RUN_OPTION_KEYS}
    unknown = params.keys() - REQUIRED_PARAMETERS - OPTIONAL_PARAMETERS
    if unknown:
        raise KeyError(f"Unknown parameters in {experiment}: {sorted(unknown)}")
    for key in ("dataset_path", "data_root", "prepared_path"):
        if key in params:
            params[key] = str(root / Path(params[key]).expanduser())
    return dict(sorted(params.items())), options, defaults


def load_config(experiment: str, path: str | Path | None = None) -> tuple[dict, dict]:
    """Load training parameters and run options from config.yaml."""
    params, options, _ = _resolve_config(experiment, path)
    return params, options


def parameter_table(experiment: str, path: str | Path | None = None):
    """Compare experiment parameters with the shared defaults."""
    import pandas as pd

    parameters, _, defaults = _resolve_config(experiment, path)
    rows = []
    for key, value in parameters.items():
        if key not in defaults:
            source = "experiment"
        elif defaults[key] != value:
            source = "override"
        else:
            source = "default"
        rows.append(
            {"parameter": key, "value": value, "default": defaults.get(key), "source": source}
        )
    return pd.DataFrame(rows).set_index("parameter")


def validate_training_config(config: dict, *, in_memory: bool = False) -> None:
    required = REQUIRED_PARAMETERS | {"output_root"}
    if in_memory:
        required.update(("dataset_path", "hvg", "knn"))
    else:
        required.update(("prepared_path", "data_root"))
        if config.get("prior_mix_gamma", 0):
            required.update(("uni_embedding_filename", "uni_barcode_filename"))
    missing = sorted(required.difference(config))
    if missing:
        raise KeyError(f"Missing training configuration keys: {missing}")
    epochs = int(config["epochs"])
    if epochs < 1:
        raise ValueError("epochs must be positive")
    if bool(config["intra_enabled"]) and not (0 <= int(config["intra_warmup_epochs"]) < epochs):
        raise ValueError("intra_warmup_epochs must satisfy 0 <= value < epochs")
    if bool(config["mnn_enabled"]) and not (1 <= int(config["mnn_pretrain_epochs"]) < epochs):
        raise ValueError("mnn_pretrain_epochs must satisfy 1 <= value < epochs")
    gamma = float(config["prior_mix_gamma"])
    if not 0 <= gamma <= 1:
        raise ValueError("prior_mix_gamma must be in [0,1]")
