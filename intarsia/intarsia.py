from __future__ import annotations

import gc
import sys
from copy import deepcopy
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING

from .model import WORKFLOWS
from .preprocessing import DISK_RECIPES, check_raw, ensure_prepared, needs_preparation
from .utils import ROOT, initialize_runtime, loaded_package_paths, reset_seeds

if TYPE_CHECKING:
    import pandas as pd

REPRESENTATIONS = {"projected", "encoder"}
CLUSTERING = {"mclust", "mclust_fixed_seed"}


class _Progress:
    def __init__(self, total, enabled):
        from tqdm import tqdm

        self.total = total
        self.bar = tqdm(
            total=100, bar_format="{n_fmt}%", mininterval=0, miniters=1, disable=not enabled
        )

    def update(self, done):
        percent = 100 * done // self.total
        if self.bar.disable or percent <= self.bar.n:
            return
        if percent >= 100:
            self.bar.n = 100
            self.bar.close()
        else:
            self.bar.update(percent - self.bar.n)


class Experiment:
    """Integrate spatial transcriptomics slices in a single run.

    Call ``preprocess``, ``train``, ``cluster``, ``plot`` and ``evaluate`` in order.
    Each instance writes to its own new directory under ``output_root``.
    """

    def __init__(
        self,
        config: dict,
        *,
        adapter: str,
        representation: str = "projected",
        refinement: bool = False,
        clustering: str = "mclust",
        output_root: str | Path | None = None,
        env_root: str | Path | None = None,
    ) -> None:
        if adapter not in WORKFLOWS:
            raise ValueError(f"Unknown adapter {adapter!r}. Choose from {sorted(WORKFLOWS)}")
        if representation not in REPRESENTATIONS:
            raise ValueError(f"representation must be one of {sorted(REPRESENTATIONS)}")
        if clustering not in CLUSTERING:
            raise ValueError(f"clustering must be one of {sorted(CLUSTERING)}")
        if refinement and (representation != "projected" or clustering != "mclust"):
            raise ValueError("Spatial refinement applies to projected embeddings with mclust")
        if representation == "encoder" and clustering != "mclust":
            raise ValueError("The encoder representation is clustered with mclust")
        initialize_runtime(config["seed"])
        loaded_package_paths()
        self._workflow = WORKFLOWS[adapter]
        if config["mnn_enabled"] and self._workflow.triplets is None:
            raise ValueError(f"{adapter} requires mnn_enabled=False")
        self.adapter = adapter
        self.representation = representation
        self.refinement = bool(refinement)
        self.clustering = clustering
        self.env_root = Path(env_root or sys.prefix).resolve()
        self.config = deepcopy(config)
        self.config["output_root"] = str(Path(output_root or ROOT / "output").resolve())
        instance = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        self.config["run_name"] = f"{config['run_name']}__run_{instance}"
        self.result_dir = Path(self.config["output_root"]) / self.config["run_name"]
        self.result = None
        self._clustered = False
        self._train_called = False
        self._inputs = None
        self._input_config = None
        if self.result_dir.exists():
            raise FileExistsError(self.result_dir)

    def preflight(self) -> dict:
        """Check inputs without preparing data or training."""
        if self.adapter in DISK_RECIPES and needs_preparation(self.config):
            report = check_raw(self.adapter, self.config)
        else:
            report = self._workflow.preflight(self.config)
        return {"inputs": report, "output_directory": str(self.result_dir)}

    def prepare(self, *, progress=None) -> dict:
        """Build missing on-disk inputs and validate them."""
        if self.adapter in DISK_RECIPES:
            ensure_prepared(self.adapter, self.config, self._workflow.preflight, progress=progress)
        return self.preflight()

    def preprocess(self, *, progress: bool = False) -> None:
        """Load the slices, spatial graph and attention prior."""
        if self._train_called:
            raise RuntimeError("Create a new Experiment before starting another run.")
        disk = self.adapter in DISK_RECIPES
        cold = disk and needs_preparation(self.config)
        if disk:
            stages = {"embryo": 16, "xenium": len(self.config["slices"]), "visium_hd": 6}
            steps = 3 + (stages[self.adapter] if cold else 0)
        else:
            steps = 2 * len(self.config["slices"]) + 2
        bar = _Progress(steps, progress)
        if self._inputs is not None and self._input_config == self.config:
            bar.update(steps)
            return
        self._inputs = None
        reset_seeds(self.config["seed"])
        if disk:
            self.prepare(progress=bar)
            bar.update(steps - 2)
            data = self._workflow.load(self.config)
        else:
            self.preflight()
            data = self._workflow.load(self.config, progress=bar)
        bar.update(steps - 1)
        self._inputs = data, self._workflow.prior(data, self.config)
        self._input_config = deepcopy(self.config)
        bar.update(steps)

    def train(self, *, progress: bool = False) -> dict:
        """Fit the model and save both embeddings."""
        if self._train_called or self.result_dir.exists():
            raise RuntimeError("This Experiment was already trained. Create a new one.")
        if self._inputs is None:
            self.preprocess(progress=progress)
        elif self.config != self._input_config:
            raise RuntimeError("Configuration changed. Run preprocess() again before training.")
        self._train_called = True
        reset_seeds(self.config["seed"])
        import torch

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        bar = _Progress(int(self.config["epochs"]), progress)
        result = self._workflow.train(
            self.config,
            self._inputs,
            self._workflow.triplets,
            on_epoch=bar.update if progress else None,
        )
        if Path(result["output"]).resolve() != self.result_dir:
            raise RuntimeError(f"Unexpected output directory: {result['output']}")
        self._inputs = None
        self.result = result
        loaded_package_paths()
        return result

    def _require_training(self) -> None:
        if self.result is None:
            raise RuntimeError("Run train() first.")

    def cluster(self) -> dict:
        """Fit Mclust and apply optional spatial refinement."""
        self._require_training()
        from .metrics import cluster_results

        paths = cluster_results(
            self.config,
            self.result_dir,
            self.env_root,
            representation=self.representation,
            clustering=self.clustering,
            refinement=self.refinement,
        )
        self._clustered = True
        return paths

    def plot(self) -> dict:
        """Plot spatial domains and UMAPs by domain and slice."""
        self._require_training()
        if not self._clustered:
            raise RuntimeError("Run cluster() before plot().")
        from .plotting import plot_results

        return plot_results(self.config, self.result_dir, self.representation)

    def evaluate(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Return the overall metrics and per-slice ARI and NMI."""
        self._require_training()
        if not self._clustered:
            raise RuntimeError("Run cluster() before evaluate().")
        from .metrics import evaluate_results

        return evaluate_results(
            self.config,
            self.result_dir,
            self.result,
            self.representation,
        )
