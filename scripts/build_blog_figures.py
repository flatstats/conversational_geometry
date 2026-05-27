from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from conversational_geometry.analysis import load_traces


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build a small set of blog-friendly figures from existing results.")
    parser.add_argument(
        "--bridged-turn-summary-csv",
        default="runs/punctuation_benchmark/bridged_temporal_all8/bridged_turn_summary.csv",
        help="Turn summary CSV from bridge_geometry_attention.py for the late-turn benchmark.",
    )
    parser.add_argument(
        "--free-turn-summary-csv",
        default="runs/punctuation_benchmark/storm_window_temporal2/aggregate/turn_summary.csv",
        help="Turn summary CSV for the free-running early-turn perturbation.",
    )
    parser.add_argument(
        "--fixed-turn-summary-csv",
        default="runs/punctuation_benchmark/storm_window_temporal2_fixed/aggregate/turn_summary.csv",
        help="Turn summary CSV for the fixed-assistant early-turn control.",
    )
    parser.add_argument(
        "--baseline-run-dir",
        default="runs/punctuation_benchmark/music_memory/question_mark",
        help="Baseline run directory for the paired PCA plot.",
    )
    parser.add_argument(
        "--injection-run-dir",
        default="runs/punctuation_benchmark/music_memory/ellipsis",
        help="Injection run directory for the paired PCA plot.",
    )
    parser.add_argument(
        "--pair-label",
        default="music_memory",
        help="Label used in the PCA figure title.",
    )
    parser.add_argument(
        "--pca-layer",
        type=int,
        default=16,
        help="Layer to use for the PCA trajectory figure.",
    )
    parser.add_argument(
        "--output-dir",
        default="runs/blog_figures",
        help="Directory where PNGs and helper CSVs will be written.",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    _plot_late_turn_temporal_profile(
        bridged_turn_summary_csv=Path(args.bridged_turn_summary_csv),
        output_path=output_dir / "figure_1_late_turn_temporal_profile.png",
    )
    _plot_turn1_control_comparison(
        free_turn_summary_csv=Path(args.free_turn_summary_csv),
        fixed_turn_summary_csv=Path(args.fixed_turn_summary_csv),
        output_path=output_dir / "figure_2_turn1_free_vs_fixed.png",
    )
    _plot_paired_turn_endpoint_pca(
        baseline_run_dir=Path(args.baseline_run_dir),
        injection_run_dir=Path(args.injection_run_dir),
        pair_label=args.pair_label,
        layer=args.pca_layer,
        output_path=output_dir / "figure_3_paired_pca_turn_endpoints.png",
    )


def _plot_late_turn_temporal_profile(*, bridged_turn_summary_csv: Path, output_path: Path) -> None:
    turn_df = pd.read_csv(bridged_turn_summary_csv)
    ordered = turn_df.sort_values(["pair_label", "turn_index"]).copy()
    average_df = (
        ordered.groupby(["turn_index", "turn_number"], as_index=False)[
            ["mean_abs_punctuation_delta", "mean_geometry_l2_distance"]
        ]
        .mean()
        .sort_values("turn_index")
    )

    fig, axes = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
    background = "#fbf8f1"
    fig.patch.set_facecolor(background)
    palette = ["#6c8ead", "#b86b77", "#c58f3d", "#4f8c7a", "#8f6bb3", "#557571", "#c97b63", "#4472c4"]

    for ax in axes:
        ax.set_facecolor(background)
        ax.grid(axis="y", alpha=0.18)
        for spine in ax.spines.values():
            spine.set_alpha(0.18)

    for color, (pair_label, case_df) in zip(palette, ordered.groupby("pair_label")):
        axes[0].plot(
            case_df["turn_number"],
            case_df["mean_abs_punctuation_delta"],
            color=color,
            alpha=0.45,
            linewidth=1.6,
            marker="o",
        )
        axes[1].plot(
            case_df["turn_number"],
            case_df["mean_geometry_l2_distance"],
            color=color,
            alpha=0.45,
            linewidth=1.6,
            marker="o",
        )

    axes[0].plot(
        average_df["turn_number"],
        average_df["mean_abs_punctuation_delta"],
        color="#c44536",
        linewidth=3.0,
        marker="o",
        markersize=7,
        label="Average across cases",
    )
    axes[1].plot(
        average_df["turn_number"],
        average_df["mean_geometry_l2_distance"],
        color="#1d4e89",
        linewidth=3.0,
        marker="o",
        markersize=7,
        label="Average across cases",
    )

    for ax in axes:
        ax.axvspan(1.5, 6.5, color="#eaf4ea", alpha=0.6, zorder=0)
        ax.axvspan(10.5, 11.5, color="#fde3cf", alpha=0.9, zorder=0)
        ax.axvspan(11.5, 12.5, color="#fff3d9", alpha=0.75, zorder=0)

    axes[0].set_ylabel("Mean Absolute\nPunctuation Delta")
    axes[0].set_title("Late-Turn Punctuation Change Produces a Sharp Local Shift")
    axes[0].legend(loc="upper right")
    axes[1].set_ylabel("Mean Geometry\nL2 Distance")
    axes[1].set_xlabel("Turn Number")
    axes[1].set_xticks(average_df["turn_number"])
    axes[1].set_xticklabels([str(int(value)) for value in average_df["turn_number"]])

    fig.suptitle("Figure 1. Temporal Profile Across the 8-Case Late-Turn Benchmark", fontsize=14, y=0.98)
    fig.text(
        0.5,
        0.012,
        "Green = pre-manipulation turns, orange = punctuation manipulation turn, pale orange = following turn.",
        ha="center",
        fontsize=10,
        color="#264653",
    )
    fig.tight_layout(rect=(0, 0.04, 1, 0.96))
    fig.savefig(output_path, dpi=220, facecolor=fig.get_facecolor())
    average_df.to_csv(output_path.with_suffix(".csv"), index=False)
    print(f"Wrote {output_path}")


def _plot_turn1_control_comparison(*, free_turn_summary_csv: Path, fixed_turn_summary_csv: Path, output_path: Path) -> None:
    free_df = pd.read_csv(free_turn_summary_csv).sort_values("turn_index")
    fixed_df = pd.read_csv(fixed_turn_summary_csv).sort_values("turn_index")

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6), sharex=True)
    background = "#fbf8f1"
    fig.patch.set_facecolor(background)
    for ax in axes:
        ax.set_facecolor(background)
        ax.grid(axis="y", alpha=0.18)
        for spine in ax.spines.values():
            spine.set_alpha(0.18)
        ax.axvspan(1.5, 2.5, color="#fde3cf", alpha=0.9, zorder=0)
        ax.axvspan(10.5, 12.5, color="#eef2ff", alpha=0.65, zorder=0)

    axes[0].plot(
        free_df["turn_number"],
        free_df["mean_abs_metric"],
        color="#b44e3a",
        marker="o",
        linewidth=2.6,
    )
    axes[1].plot(
        fixed_df["turn_number"],
        fixed_df["mean_abs_metric"],
        color="#2f6b57",
        marker="o",
        linewidth=2.6,
    )

    axes[0].set_title("Free-Running After Turn 1 Change")
    axes[1].set_title("Later Assistant Turns Held Fixed")
    axes[0].set_ylabel("Mean Absolute Punctuation Delta")
    for ax in axes:
        ax.set_xlabel("Turn Number")
        ax.set_xticks(sorted(set(free_df["turn_number"]).union(set(fixed_df["turn_number"]))))

    fig.suptitle("Figure 2. Early Punctuation Change Only Explodes Later When the Conversation Is Allowed to Drift", fontsize=13.5, y=0.99)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(output_path, dpi=220, facecolor=fig.get_facecolor())
    combined = pd.concat(
        [
            free_df.assign(condition="free_running"),
            fixed_df.assign(condition="fixed_assistant"),
        ],
        ignore_index=True,
    )
    combined.to_csv(output_path.with_suffix(".csv"), index=False)
    print(f"Wrote {output_path}")


def _plot_paired_turn_endpoint_pca(
    *,
    baseline_run_dir: Path,
    injection_run_dir: Path,
    pair_label: str,
    layer: int,
    output_path: Path,
) -> None:
    baseline = _load_turn_start_vectors(baseline_run_dir, layer=layer).assign(condition="question_mark")
    injection = _load_turn_start_vectors(injection_run_dir, layer=layer).assign(condition="ellipsis")
    combined = pd.concat([baseline, injection], ignore_index=True)
    matrix = np.vstack(combined["vector"].to_list())
    coords = _pca_2d(matrix)
    combined["pc1"] = coords[:, 0]
    combined["pc2"] = coords[:, 1]

    fig, ax = plt.subplots(figsize=(8.4, 7.4))
    background = "#fbf8f1"
    fig.patch.set_facecolor(background)
    ax.set_facecolor(background)
    ax.grid(alpha=0.16)
    for spine in ax.spines.values():
        spine.set_alpha(0.18)

    colors = {"question_mark": "#22577a", "ellipsis": "#c44536"}
    labels = {"question_mark": "Question mark", "ellipsis": "Ellipsis"}
    for condition, condition_df in combined.groupby("condition"):
        ax.plot(
            condition_df["pc1"],
            condition_df["pc2"],
            marker="o",
            linewidth=2.2,
            markersize=5,
            color=colors[condition],
            alpha=0.9,
            label=labels[condition],
        )
        for row in condition_df.itertuples(index=False):
            if row.turn_number in {1, 11, 12}:
                ax.annotate(
                    str(int(row.turn_number)),
                    (row.pc1, row.pc2),
                    textcoords="offset points",
                    xytext=(5, 4),
                    fontsize=9,
                    color=colors[condition],
                )

    ax.scatter(
        combined[combined["turn_number"] == 11]["pc1"],
        combined[combined["turn_number"] == 11]["pc2"],
        s=130,
        facecolors="none",
        edgecolors="#8a5a00",
        linewidths=1.6,
        label="Manipulation turn",
    )
    ax.set_title(f"Figure 3. Turn-Start Trajectory Endpoints in PCA Space ({pair_label}, layer {layer})")
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(output_path, dpi=220, facecolor=fig.get_facecolor())
    combined.drop(columns=["vector"]).to_csv(output_path.with_suffix(".csv"), index=False)
    print(f"Wrote {output_path}")


def _load_turn_start_vectors(run_dir: Path, *, layer: int) -> pd.DataFrame:
    df = load_traces(run_dir)
    subset = df[
        (df["event"] == "generation")
        & (df["turn_token_index"] == 0)
        & (df["layer"] == layer)
    ].dropna(subset=["vector"]).copy()
    if subset.empty:
        raise ValueError(f"No saved vectors found for {run_dir} at layer {layer}.")
    subset = subset.sort_values("turn_index").reset_index(drop=True)
    subset["turn_number"] = subset["turn_index"] + 1
    return subset[["turn_index", "turn_number", "vector"]]


def _pca_2d(matrix: np.ndarray) -> np.ndarray:
    centered = matrix - matrix.mean(axis=0, keepdims=True)
    _, _, vh = np.linalg.svd(centered, full_matrices=False)
    components = vh[:2]
    return centered @ components.T


if __name__ == "__main__":
    main()
