#!/usr/bin/env python3
"""Analyze five-seed ablation results with paired-by-seed comparisons."""
from __future__ import annotations
import argparse
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

DISPLAY = {
    "centralized_nn": "Centralized NN",
    "federated_no_dp_non_iid": "FedAvg, no DP, non-IID",
    "federated_dp_non_iid": "FedAvg, DP, non-IID",
    "federated_no_dp_iid": "FedAvg, no DP, IID",
    "federated_dp_iid": "FedAvg, DP, IID",
}
METRICS = ["pr_auc", "roc_auc", "precision", "recall", "f1", "f2"]

def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results-dir", type=Path,
                   default=Path("experiments/results/ablation_multiseed"))
    return p.parse_args()

def main():
    args = parse_args()
    root = args.results_dir.resolve()
    source = root / "ablation_per_seed.csv"
    if not source.exists():
        raise FileNotFoundError(f"Missing {source}")
    df = pd.read_csv(source)
    required = {"seed", "experiment", *METRICS}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    df["seed"] = pd.to_numeric(df["seed"], errors="raise").astype(int)
    for m in METRICS:
        df[m] = pd.to_numeric(df[m], errors="coerce")

    expected = set(DISPLAY)
    observed = set(df.experiment.unique())
    if expected != observed:
        raise ValueError(f"Expected configurations {sorted(expected)}; got {sorted(observed)}")
    if df.duplicated(["seed", "experiment"]).any():
        raise ValueError("Duplicate seed/configuration rows detected.")
    counts = df.groupby("experiment").seed.nunique()
    if any(counts.get(k, 0) != 5 for k in expected):
        raise ValueError(f"Expected five seeds per configuration; got {counts.to_dict()}")
    seed_sets = [set(df.loc[df.experiment == k, "seed"]) for k in expected]
    if any(s != seed_sets[0] for s in seed_sets[1:]):
        raise ValueError("Configurations do not share the same five seeds.")

    out = root / "analysis"
    figs = out / "figures"
    figs.mkdir(parents=True, exist_ok=True)

    summary_rows = []
    for exp, label in DISPLAY.items():
        part = df[df.experiment == exp]
        row = {"experiment": exp, "label": label, "n_seeds": part.seed.nunique()}
        for m in METRICS:
            row[f"{m}_mean"] = part[m].mean()
            row[f"{m}_std"] = part[m].std(ddof=1)
        if "max_client_epsilon" in df.columns:
            eps = pd.to_numeric(part["max_client_epsilon"], errors="coerce")
            row["max_client_epsilon_mean"] = eps.mean()
            row["max_client_epsilon_std"] = eps.std(ddof=1)
        summary_rows.append(row)
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(out / "ablation_analysis_summary.csv", index=False)

    contrasts = [
        ("DP effect, non-IID", "federated_no_dp_non_iid", "federated_dp_non_iid",
         "DP enabled minus disabled, non-IID partition"),
        ("DP effect, IID", "federated_no_dp_iid", "federated_dp_iid",
         "DP enabled minus disabled, IID partition"),
        ("Partition effect, no DP", "federated_no_dp_non_iid", "federated_no_dp_iid",
         "IID minus non-IID partition, no DP"),
        ("Partition effect, DP", "federated_dp_non_iid", "federated_dp_iid",
         "IID minus non-IID partition, with DP"),
        ("FedAvg IID no-DP vs centralized", "centralized_nn", "federated_no_dp_iid",
         "FedAvg IID without DP minus centralized NN"),
    ]
    effect_rows = []
    for title, left, right, description in contrasts:
        a = df[df.experiment == left].set_index("seed")
        b = df[df.experiment == right].set_index("seed")
        common = sorted(set(a.index) & set(b.index))
        row = {"comparison": title, "contrast": description,
               "left_configuration": left, "right_configuration": right,
               "n_paired_seeds": len(common)}
        for m in METRICS:
            delta = b.loc[common, m] - a.loc[common, m]
            row[f"{m}_mean_difference"] = delta.mean()
            row[f"{m}_std_difference"] = delta.std(ddof=1)
        effect_rows.append(row)
    effects = pd.DataFrame(effect_rows)
    effects.to_csv(out / "ablation_paired_effects.csv", index=False)

    # Metric plots: mean with one-standard-deviation error bars.
    for m in METRICS:
        ordered = summary.set_index("experiment").loc[list(DISPLAY)]
        x = np.arange(len(DISPLAY))
        fig, ax = plt.subplots(figsize=(10, 5.5))
        ax.bar(x, ordered[f"{m}_mean"], yerr=ordered[f"{m}_std"], capsize=4)
        ax.set_xticks(x)
        ax.set_xticklabels(list(DISPLAY.values()), rotation=18, ha="right")
        ax.set_ylabel(m.replace("_", " ").upper())
        ax.set_title(f"{m.replace('_', ' ').title()} across five seeds")
        ax.grid(axis="y", alpha=.25)
        ax.set_axisbelow(True)
        fig.tight_layout()
        fig.savefig(figs / f"{m}_comparison.png", dpi=180)
        plt.close(fig)

    # Focused factorial plot for federated PR-AUC.
    ids = ["federated_no_dp_non_iid", "federated_dp_non_iid",
           "federated_no_dp_iid", "federated_dp_iid"]
    labels = ["No DP\\nnon-IID", "DP\\nnon-IID", "No DP\\nIID", "DP\\nIID"]
    ordered = summary.set_index("experiment").loc[ids]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(np.arange(4), ordered.pr_auc_mean, yerr=ordered.pr_auc_std, capsize=4)
    ax.set_xticks(np.arange(4))
    ax.set_xticklabels(labels)
    ax.set_ylabel("PR-AUC")
    ax.set_title("DP and client partitioning comparison")
    ax.grid(axis="y", alpha=.25)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(figs / "dp_partition_pr_auc_comparison.png", dpi=180)
    plt.close(fig)

    def f(x):
        return "n/a" if pd.isna(x) else f"{x:.4f}"

    lines = [
        "# Multi-seed ablation analysis", "",
        f"- Seeds: {', '.join(map(str, sorted(df.seed.unique())))}",
        f"- Observations: {len(df)} (five configurations per seed)",
        "- All contrasts are paired by seed.",
        "- The same patient-group-disjoint train/validation/test split is reused.",
        "", "## Aggregate performance", "",
        "| Configuration | PR-AUC | ROC-AUC | Precision | Recall | F1 | F2 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for exp, label in DISPLAY.items():
        r = summary[summary.experiment == exp].iloc[0]
        cells = [label] + [f"{f(r[m+'_mean'])} ± {f(r[m+'_std'])}" for m in METRICS]
        lines.append("| " + " | ".join(cells) + " |")
    lines += ["", "## Paired effects", "",
              "Differences are right configuration minus left configuration, paired within seed.",
              "", "| Comparison | Δ PR-AUC | Δ ROC-AUC | Δ Precision | Δ Recall | Δ F1 | Δ F2 |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for _, r in effects.iterrows():
        cells = [r.comparison] + [f(r[f"{m}_mean_difference"]) for m in METRICS]
        lines.append("| " + " | ".join(cells) + " |")

    e = effects.set_index("comparison")
    lines += [
        "", "## Interpretation", "",
        f"- DP changed PR-AUC by {e.loc['DP effect, non-IID','pr_auc_mean_difference']:+.4f} "
        "on non-IID partitions and "
        f"{e.loc['DP effect, IID','pr_auc_mean_difference']:+.4f} on IID partitions.",
        f"- Switching non-IID to IID changed PR-AUC by "
        f"{e.loc['Partition effect, no DP','pr_auc_mean_difference']:+.4f} without DP "
        "and "
        f"{e.loc['Partition effect, DP','pr_auc_mean_difference']:+.4f} with DP.",
        "- These effects are specific to this dataset, model, partitioning method, and "
        "training configuration; they are not universal properties of federated learning.",
        "", "## Privacy accounting", "",
    ]
    if "max_client_epsilon" in df.columns:
        for exp in ["federated_no_dp_non_iid", "federated_dp_non_iid",
                    "federated_no_dp_iid", "federated_dp_iid"]:
            vals = pd.to_numeric(df.loc[df.experiment == exp, "max_client_epsilon"],
                                 errors="coerce")
            lines.append(f"- {DISPLAY[exp]}: max-client epsilon "
                         f"{vals.mean():.4f} ± {vals.std(ddof=1):.4f}.")
    lines += [
        "", "These are experimental basic-composition accounting estimates, not formal "
        "privacy guarantees. Secure RNG was disabled.",
        "", "## Limitations", "",
        "- Seeds vary training and, where applicable, partition randomness on one fixed "
        "patient-group-disjoint split. They do not measure uncertainty from resampling "
        "the population or creating new data splits.",
        "- Five seeds are a stability check, not a basis for strong statistical-significance claims.",
        "- Clients are simulated partitions of one public dataset, not actual hospitals.",
        "- FedAvg runs in one process and does not implement secure aggregation or real "
        "cross-hospital deployment.",
        "- Secure RNG was disabled; privacy accounting and threat-model assumptions need "
        "further validation before formal privacy claims.",
        "- The centralized and federated optimization procedures are not identical, even "
        "though the nominal epoch budget is matched.",
        "- This is a research/portfolio experiment, not clinical validation or a clinical tool.",
        "", "## Figures", "",
        "See `figures/` for metric comparisons with standard-deviation error bars and "
        "the DP/partition PR-AUC comparison.", "",
    ]
    (out / "ablation_findings.md").write_text("\\n".join(lines), encoding="utf-8")

    print(f"Analyzed {len(df)} rows across {df.seed.nunique()} seeds.")
    print(f"Outputs: {out}")
    print("Paired PR-AUC effects (right minus left):")
    for _, r in effects.iterrows():
        print(f"  {r.comparison}: {r.pr_auc_mean_difference:+.6f}")

if __name__ == "__main__":
    main()
