"""Run a five-seed controlled ablation of centralized and federated models.

Runs five conditions for every seed:
  1. Centralized ReadmissionNet (no DP)
  2. FedAvg, no DP, Dirichlet/non-IID clients
  3. FedAvg, DP, Dirichlet/non-IID clients
  4. FedAvg, no DP, IID clients
  5. FedAvg, DP, IID clients

The existing patient-group-disjoint train/validation/test split is reused for
all runs. Seeds vary model initialization, minibatch order, DP noise, and
federated client partitioning; they do NOT create independent data splits.

All runs are sequential. Every run writes to its own artifact directory.
The original experiments/results/seed_42 baseline is never touched.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.config import ROOT
from src.data import load_split, prepare_data
from src.metrics import binary_metrics, choose_threshold
from src.model import ReadmissionNet


DEFAULT_SEEDS = [42, 123, 2025, 7, 99]
DEFAULT_OUTPUT = ROOT / "experiments" / "results" / "ablation_multiseed"
DEVICE = torch.device("cpu")

FEDERATED_CONDITIONS = [
    ("federated_no_dp_non_iid", False, "dirichlet"),
    ("federated_dp_non_iid", True, "dirichlet"),
    ("federated_no_dp_iid", False, "iid"),
    ("federated_dp_iid", True, "iid"),
]

METRIC_COLUMNS = [
    "pr_auc",
    "roc_auc",
    "precision",
    "recall",
    "f1",
    "f2",
    "threshold",
    "max_client_epsilon",
]


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch for a reproducible run."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)


def positive_probabilities(model: nn.Module, X: np.ndarray) -> np.ndarray:
    model.eval()
    with torch.no_grad():
        logits = model(torch.from_numpy(X).float())
        return torch.softmax(logits, dim=1)[:, 1].cpu().numpy()


def train_centralized_nn(
    seed: int,
    output_dir: Path,
    epochs: int,
    batch_size: int,
) -> dict[str, Any]:
    """Train the centralized neural network using the same split and budget."""
    seed_everything(seed)
    X_train, y_train, _ = load_split("train")
    X_val, y_val, _ = load_split("validation")
    X_test, y_test, _ = load_split("test")

    counts = np.bincount(y_train.astype(int), minlength=2)
    if np.any(counts == 0):
        raise ValueError("Both classes must be present in the training set.")
    class_weights = (len(y_train) / (2.0 * counts)).astype(np.float32)

    model = ReadmissionNet(X_train.shape[1]).to(DEVICE)
    dataset = TensorDataset(
        torch.from_numpy(X_train).float(),
        torch.from_numpy(y_train).long(),
    )
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.CrossEntropyLoss(
        weight=torch.as_tensor(class_weights, dtype=torch.float32)
    )

    model.train()
    for epoch in range(epochs):
        running_loss = 0.0
        seen = 0
        for xb, yb in loader:
            optimizer.zero_grad()
            logits = model(xb)
            loss = loss_fn(logits, yb)
            loss.backward()
            optimizer.step()
            running_loss += float(loss.item()) * len(yb)
            seen += len(yb)
        print(
            f"[seed={seed}] Centralized NN epoch "
            f"{epoch + 1}/{epochs}: loss={running_loss / seen:.6f}",
            flush=True,
        )

    val_prob = positive_probabilities(model, X_val)
    threshold = float(choose_threshold(y_val, val_prob))
    test_prob = positive_probabilities(model, X_test)
    metrics = binary_metrics(y_test, test_prob, threshold)

    output_dir.mkdir(parents=True, exist_ok=True)
    model_path = output_dir / "centralized_nn_model.pt"
    torch.save(
        {
            "state_dict": model.state_dict(),
            "input_dim": X_train.shape[1],
            "threshold": threshold,
            "class_weights": class_weights.tolist(),
            "random_state": seed,
            "epochs": epochs,
            "batch_size": batch_size,
        },
        model_path,
    )

    report = {
        "experiment_type": "centralized_neural_network",
        "condition": "centralized_nn",
        "random_state": seed,
        "dp_enabled": False,
        "client_partition": "not_applicable",
        "epochs": epochs,
        "batch_size": batch_size,
        "threshold": threshold,
        "class_counts": counts.tolist(),
        "class_weights": class_weights.tolist(),
        "test_metrics": metrics,
        "model_path": str(model_path),
        "reused_existing_reference": False,
    }
    (output_dir / "centralized_nn_metrics.json").write_text(
        json.dumps(report, indent=2)
    )
    return report


def run_federated_condition(
    seed: int,
    name: str,
    dp_enabled: bool,
    partition: str,
    output_root: Path,
    rounds: int,
    local_epochs: int,
    batch_size: int,
    clients: int,
    alpha: float,
    noise: float,
    clip: float,
    delta: float,
) -> dict[str, Any]:
    """Run one federated configuration in an isolated subprocess."""
    artifact_dir = output_root / name / "artifacts"
    artifact_dir.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env.update(
        {
            "RANDOM_STATE": str(seed),
            "DETERMINISTIC_TRAINING": "true",
            "FEDERATED_DP_ENABLED": "true" if dp_enabled else "false",
            "CLIENT_PARTITION": partition,
            "FEDERATED_CLIENTS": str(clients),
            "FEDERATED_ROUNDS": str(rounds),
            "LOCAL_EPOCHS": str(local_epochs),
            "BATCH_SIZE": str(batch_size),
            "DIRICHLET_ALPHA": str(alpha),
            "DP_NOISE_MULTIPLIER": str(noise),
            "DP_MAX_GRAD_NORM": str(clip),
            "DP_DELTA": str(delta),
            "ARTIFACT_DIR": str(artifact_dir),
            "OMP_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "PYTHONFAULTHANDLER": "1",
        }
    )

    print(
        f"\n{'=' * 78}\n"
        f"Seed {seed}: {name} | DP={dp_enabled} | partition={partition}\n"
        f"{'=' * 78}",
        flush=True,
    )
    subprocess.run(
        [sys.executable, "-m", "src.train_federated"],
        cwd=ROOT,
        env=env,
        check=True,
    )

    metrics_path = artifact_dir / "federated_metrics.json"
    model_path = artifact_dir / "federated_model.pt"
    if not metrics_path.exists() or not model_path.exists():
        raise RuntimeError(
            f"Federated training did not produce expected artifacts in {artifact_dir}"
        )

    report = json.loads(metrics_path.read_text())
    report["condition"] = name
    report["model_path"] = str(model_path)
    report["reused_existing_reference"] = False
    return report


def flatten_report(
    seed: int,
    condition: str,
    report: dict[str, Any],
) -> dict[str, Any]:
    """Flatten centralized/federated report schemas into one comparable row."""
    metrics = report.get("test_metrics", report)
    confusion = metrics.get("confusion_matrix", [[None, None], [None, None]])

    epsilon = report.get("max_client_epsilon_basic_composition_bound")
    if epsilon is None:
        per_client = report.get("client_epsilon_basic_composition_bound")
        if per_client:
            epsilon = max(per_client)

    return {
        "seed": seed,
        "experiment": condition,
        "approach": report.get("experiment_type"),
        "dp_enabled": report.get("dp_enabled", False),
        "client_partition": report.get("client_partition", "not_applicable"),
        "threshold": report.get("threshold"),
        "pr_auc": metrics.get("pr_auc"),
        "roc_auc": metrics.get("roc_auc"),
        "precision": metrics.get("precision"),
        "recall": metrics.get("recall"),
        "f1": metrics.get("f1"),
        "f2": metrics.get("f2"),
        "true_negatives": confusion[0][0],
        "false_positives": confusion[0][1],
        "false_negatives": confusion[1][0],
        "true_positives": confusion[1][1],
        "max_client_epsilon": epsilon,
        "reused_existing_reference": report.get(
            "reused_existing_reference", False
        ),
    }


def aggregate_results(per_run: pd.DataFrame) -> pd.DataFrame:
    """Calculate mean and sample standard deviation across seeds per condition."""
    rows: list[dict[str, Any]] = []
    for condition, group in per_run.groupby("experiment", sort=False):
        row: dict[str, Any] = {
            "experiment": condition,
            "n_seeds": int(group["seed"].nunique()),
        }
        for metric in METRIC_COLUMNS:
            values = pd.to_numeric(group[metric], errors="coerce").dropna()
            row[f"{metric}_mean"] = (
                float(values.mean()) if len(values) else None
            )
            # A one-seed sample standard deviation is undefined, not zero.
            row[f"{metric}_std"] = (
                float(values.std(ddof=1)) if len(values) >= 2 else None
            )
        rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=DEFAULT_SEEDS,
        help=f"Random seeds (default: {DEFAULT_SEEDS})",
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--local-epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--clients", type=int, default=3)
    parser.add_argument("--dirichlet-alpha", type=float, default=5.0)
    parser.add_argument("--noise", type=float, default=1.1)
    parser.add_argument("--clip", type=float, default=1.0)
    parser.add_argument("--delta", type=float, default=1e-5)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    if not args.seeds or len(set(args.seeds)) != len(args.seeds):
        raise ValueError("Provide at least one unique seed.")
    if args.rounds < 1 or args.local_epochs < 1 or args.batch_size < 1:
        raise ValueError("Rounds, local epochs, and batch size must be positive.")
    if args.clients < 2:
        raise ValueError("At least two federated clients are required.")
    if not 0 < args.delta < 1:
        raise ValueError("Delta must be between 0 and 1.")
    if args.noise <= 0 or args.clip <= 0 or args.dirichlet_alpha <= 0:
        raise ValueError("Noise, clipping norm, and Dirichlet alpha must be positive.")

    output_dir = args.output_dir
    if not output_dir.is_absolute():
        output_dir = ROOT / output_dir

    if output_dir.exists() and any(output_dir.iterdir()):
        if not args.overwrite:
            raise FileExistsError(
                f"{output_dir} already contains files. Choose a new --output-dir "
                "or pass --overwrite to replace only this ablation output directory."
            )
        import shutil
        shutil.rmtree(output_dir)

    # Protect the user's CPU-only environment from oversubscription/SIGILL issues.
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("PYTHONFAULTHANDLER", "1")
    torch.set_num_threads(1)

    processed_train = ROOT / "data" / "processed" / "train.npz"
    if not processed_train.exists():
        prepare_data()

    output_dir.mkdir(parents=True, exist_ok=True)
    all_reports: dict[str, dict[str, Any]] = {}
    rows: list[dict[str, Any]] = []

    print(f"Project root: {ROOT}")
    print(f"Output directory: {output_dir}")
    print(f"Seeds: {args.seeds}")
    print(
        f"Planned runs: {len(args.seeds)} seeds x 5 conditions "
        f"= {len(args.seeds) * 5} sequential training runs"
    )
    print(
        "Split: existing patient-group-disjoint train/validation/test split "
        "(fixed across seeds)"
    )

    for seed in args.seeds:
        seed_dir = output_dir / f"seed_{seed}"
        seed_dir.mkdir(parents=True, exist_ok=True)
        seed_reports: dict[str, Any] = {}

        central_name = "centralized_nn"
        central_report = train_centralized_nn(
            seed=seed,
            output_dir=seed_dir / central_name,
            epochs=args.rounds * args.local_epochs,
            batch_size=args.batch_size,
        )
        seed_reports[central_name] = central_report
        rows.append(flatten_report(seed, central_name, central_report))

        for name, dp_enabled, partition in FEDERATED_CONDITIONS:
            report = run_federated_condition(
                seed=seed,
                name=name,
                dp_enabled=dp_enabled,
                partition=partition,
                output_root=seed_dir,
                rounds=args.rounds,
                local_epochs=args.local_epochs,
                batch_size=args.batch_size,
                clients=args.clients,
                alpha=args.dirichlet_alpha,
                noise=args.noise,
                clip=args.clip,
                delta=args.delta,
            )
            seed_reports[name] = report
            rows.append(flatten_report(seed, name, report))

        all_reports[str(seed)] = seed_reports
        (seed_dir / "seed_summary.json").write_text(
            json.dumps(seed_reports, indent=2)
        )

        # Persist progress after each completed seed so partial work is retained.
        progress = pd.DataFrame(rows)
        progress.to_csv(output_dir / "ablation_per_seed.csv", index=False)
        (output_dir / "ablation_per_seed.json").write_text(
            json.dumps(all_reports, indent=2)
        )
        print(
            f"\nCompleted seed {seed}. "
            f"Progress saved to {output_dir / 'ablation_per_seed.csv'}",
            flush=True,
        )

    per_seed = pd.DataFrame(rows)
    aggregate = aggregate_results(per_seed)
    per_seed.to_csv(output_dir / "ablation_per_seed.csv", index=False)
    aggregate.to_csv(output_dir / "ablation_mean_std.csv", index=False)

    summary = {
        "seeds": args.seeds,
        "number_of_seeds": len(args.seeds),
        "conditions_per_seed": 5,
        "total_training_runs": len(args.seeds) * 5,
        "split": (
            "One existing patient-group-disjoint train/validation/test split "
            "reused across all seeds"
        ),
        "interpretation": (
            "Seed variation measures training initialization, minibatch order, "
            "DP noise, and federated partition variability conditional on the "
            "fixed split. It is not independent data-sampling uncertainty."
        ),
        "threshold_selection": (
            "Threshold selected on validation data using choose_threshold "
            "(F2 objective); test data used only for final evaluation."
        ),
        "centralized_nn_epochs": args.rounds * args.local_epochs,
        "federated_rounds": args.rounds,
        "federated_local_epochs": args.local_epochs,
        "clients": args.clients,
        "batch_size": args.batch_size,
        "dirichlet_alpha": args.dirichlet_alpha,
        "dp_noise_multiplier": args.noise,
        "dp_max_grad_norm": args.clip,
        "dp_delta_total": args.delta,
        "privacy_note": (
            "Epsilon is the trainer's per-client basic-composition estimate "
            "across rounds, not a formal end-to-end privacy certification. "
            "The simulation is in-process, has no secure aggregation, and "
            "does not constitute a real distributed deployment."
        ),
        "clinical_note": (
            "Research/portfolio demonstration only; not clinically validated "
            "and not intended for real-world clinical decisions."
        ),
        "reports_by_seed": all_reports,
    }
    (output_dir / "ablation_summary.json").write_text(
        json.dumps(summary, indent=2)
    )

    print("\nMULTI-SEED ABLATION: MEAN AND STANDARD DEVIATION")
    print(aggregate.to_string(index=False))
    print(f"\nSaved per-seed results: {output_dir / 'ablation_per_seed.csv'}")
    print(f"Saved aggregate results: {output_dir / 'ablation_mean_std.csv'}")
    print(f"Saved JSON summary: {output_dir / 'ablation_summary.json'}")


if __name__ == "__main__":
    main()
