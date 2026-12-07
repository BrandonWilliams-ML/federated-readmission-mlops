"""Run centralized and federated experiments across multiple training seeds.

The already-prepared patient-group train/validation/test split is reused for
every run. This script refuses to call prepare_data() and checks that all
processed split files already exist.

Usage from the repository root:
    python experiments/run_multiseed.py
    python experiments/run_multiseed.py --seeds 42 123 2025 7 99
    python experiments/run_multiseed.py --models centralized
    python experiments/run_multiseed.py --overwrite
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import statistics
import subprocess
import sys
from pathlib import Path

import joblib

ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = ROOT / "data" / "processed"
RESULTS_DIR = ROOT / "experiments" / "results"
DEFAULT_SEEDS = [42, 123, 2025, 7, 99]
METRICS = ("pr_auc", "roc_auc", "precision", "recall", "f1", "f2", "threshold")


def require_prepared_data() -> None:
    required = [
        PROCESSED_DIR / "metadata.json",
        PROCESSED_DIR / "preprocessor.joblib",
        PROCESSED_DIR / "train.npz",
        PROCESSED_DIR / "validation.npz",
        PROCESSED_DIR / "test.npz",
    ]
    missing = [str(path.relative_to(ROOT)) for path in required if not path.is_file()]
    if missing:
        raise SystemExit(
            "Prepared data is incomplete. This runner will not regenerate splits.\n"
            "Missing files:\n  - " + "\n  - ".join(missing)
        )


def run_training(model_name: str, seed: int, artifact_dir: Path) -> None:
    env = os.environ.copy()
    env["RANDOM_STATE"] = str(seed)
    env["PYTHONHASHSEED"] = str(seed)
    env["ARTIFACT_DIR"] = str(artifact_dir.resolve())

    command = [sys.executable, "-m", f"src.train_{model_name}"]
    print(
        f"\n{'=' * 78}\n"
        f"MODEL={model_name} | SEED={seed}\n"
        f"ARTIFACT_DIR={artifact_dir}\n"
        f"COMMAND={' '.join(command)}\n"
        f"{'=' * 78}",
        flush=True,
    )
    subprocess.run(command, cwd=ROOT, env=env, check=True)


def load_run_result(model_name: str, seed: int, artifact_dir: Path) -> dict:
    if model_name == "centralized":
        metrics_path = artifact_dir / "centralized_metrics.json"
        model_path = artifact_dir / "centralized_model.joblib"
        if not metrics_path.is_file() or not model_path.is_file():
            raise FileNotFoundError(
                f"Centralized outputs missing for seed {seed}: {artifact_dir}"
            )
        metrics = json.loads(metrics_path.read_text())
        model_artifact = joblib.load(model_path)
        threshold = float(model_artifact["threshold"])
    else:
        metrics_path = artifact_dir / "federated_metrics.json"
        if not metrics_path.is_file():
            raise FileNotFoundError(
                f"Federated metrics missing for seed {seed}: {metrics_path}"
            )
        report = json.loads(metrics_path.read_text())
        metrics = report["test_metrics"]
        threshold = float(report["threshold"])

    row = {
        "model": model_name,
        "seed": seed,
        "threshold": threshold,
    }
    for key in METRICS:
        if key != "threshold" and key in metrics:
            row[key] = float(metrics[key])

    if model_name == "federated":
        row["max_client_epsilon"] = max(
            report.get("client_epsilon_basic_composition_bound", [0.0])
        )
    return row


def aggregate(rows: list[dict]) -> dict:
    output = {}
    for model_name in sorted({row["model"] for row in rows}):
        model_rows = [row for row in rows if row["model"] == model_name]
        output[model_name] = {}
        metric_names = sorted(
            set().union(*(row.keys() for row in model_rows))
            - {"model", "seed"}
        )
        for metric in metric_names:
            values = [
                float(row[metric])
                for row in model_rows
                if row.get(metric) is not None
            ]
            if values:
                output[model_name][metric] = {
                    "mean": statistics.mean(values),
                    "std": statistics.stdev(values) if len(values) > 1 else 0.0,
                    "n": len(values),
                }
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--seeds", nargs="+", type=int, default=DEFAULT_SEEDS,
        help=f"Training seeds (default: {DEFAULT_SEEDS})",
    )
    parser.add_argument(
        "--models", nargs="+", choices=("centralized", "federated"),
        default=["centralized", "federated"],
        help="Models to run (default: both)",
    )
    parser.add_argument(
        "--overwrite", action="store_true",
        help="Allow existing per-seed outputs to be overwritten",
    )
    args = parser.parse_args()

    if len(set(args.seeds)) != len(args.seeds):
        raise SystemExit("Seed list contains duplicates.")
    require_prepared_data()

    metadata = json.loads((PROCESSED_DIR / "metadata.json").read_text())
    print("Reusing the existing prepared data; prepare_data() will not be called.")
    print("Split row counts:", metadata.get("split_rows", "not recorded"))
    print("Source SHA256:", metadata.get("source_sha256", "not recorded"))

    planned_dirs = [
        RESULTS_DIR / f"seed_{seed}" / "artifacts"
        for seed in args.seeds
    ]
    if not args.overwrite:
        existing = [
            str(path)
            for path in planned_dirs
            if path.exists() and any(path.iterdir())
        ]
        if existing:
            raise SystemExit(
                "Some seed artifact directories already contain files:\n  - "
                + "\n  - ".join(existing)
                + "\nUse --overwrite to replace those per-seed outputs."
            )

    rows = []
    for seed, artifact_dir in zip(args.seeds, planned_dirs):
        artifact_dir.mkdir(parents=True, exist_ok=True)
        for model_name in args.models:
            run_training(model_name, seed, artifact_dir)
            rows.append(load_run_result(model_name, seed, artifact_dir))

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = RESULTS_DIR / "multiseed_results.csv"
    fields = sorted(set().union(*(row.keys() for row in rows)))
    with csv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    summary = {
        "seeds": args.seeds,
        "models": args.models,
        "split_protocol": (
            "One fixed, patient-group-disjoint train/validation/test split reused "
            "for all seeds. Training initialization and federated client "
            "partitioning vary by seed."
        ),
        "test_protocol": (
            "Thresholds selected on validation data only; held-out test data "
            "evaluated after training."
        ),
        "source_dataset_metadata": metadata,
        "runs": rows,
        "aggregate_mean_std": aggregate(rows),
        "interpretation_limit": (
            "These results estimate training-seed and federated-partition "
            "variability conditional on one fixed split. They do not estimate "
            "full data-sampling uncertainty or establish clinical validity."
        ),
    }
    summary_path = RESULTS_DIR / "multiseed_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2))

    print("\nMULTI-SEED SUMMARY")
    print(json.dumps(summary["aggregate_mean_std"], indent=2))
    print(f"\nCSV: {csv_path}")
    print(f"Summary: {summary_path}")


if __name__ == "__main__":
    main()
