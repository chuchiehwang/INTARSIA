from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml


def parse_overrides(pairs: list[str], config: dict) -> dict:
    overrides = {}
    for pair in pairs:
        key, separator, text = pair.partition("=")
        if not separator:
            raise SystemExit(f"--set expects KEY=VALUE, got {pair!r}")
        if key not in config:
            raise SystemExit(f"Unknown parameter {key!r} (see config.yaml)")
        value, current = yaml.safe_load(text), config[key]
        if isinstance(current, float) and type(value) is int:
            value = float(value)
        if current is not None and value is not None and type(value) is not type(current):
            raise SystemExit(f"{key} is {type(current).__name__}, got {text!r}")
        overrides[key] = value
    return overrides


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run an INTARSIA experiment.")
    parser.add_argument("experiment", nargs="?", help="experiment ID, e.g. 01_DLPFC_Donor1")
    parser.add_argument("--list", action="store_true", help="list the experiments and exit")
    parser.add_argument(
        "--set",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="override one parameter (repeatable)",
    )
    parser.add_argument("--config", "--config-dir", type=Path, help="path to config.yaml")
    parser.add_argument(
        "--output-root", type=Path, help="parent of the run directory (default: output/)"
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--preflight-only", action="store_true", help="check the inputs and exit")
    mode.add_argument("--prepare-only", action="store_true", help="prepare missing inputs and exit")
    parser.add_argument(
        "--no-figures", action="store_true", help="skip the spatial and UMAP figures"
    )
    args = parser.parse_args(argv)

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from intarsia import Experiment, list_experiments, load_config

    if args.list:
        print("\n".join(list_experiments(args.config)))
        return 0
    if args.experiment is None:
        parser.error("an experiment ID is required (see --list)")

    config, run_options = load_config(args.experiment, args.config)
    config.update(parse_overrides(args.set, config))
    experiment = Experiment(config, **run_options, output_root=args.output_root)
    if args.preflight_only or args.prepare_only:
        report = experiment.prepare() if args.prepare_only else experiment.preflight()
        print(json.dumps(report["inputs"], indent=2, default=str, ensure_ascii=False))
        return 0

    experiment.preprocess(progress=True)
    experiment.train(progress=True)
    experiment.cluster()
    if not args.no_figures:
        experiment.plot()
    summary, _ = experiment.evaluate()
    print(summary[["ARI", "NMI", "cLISI", "iLISI"]].round(4).to_string(index=False))
    print(f"Results: {experiment.result_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
