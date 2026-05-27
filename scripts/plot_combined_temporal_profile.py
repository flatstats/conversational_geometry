from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Plot combined benchmark temporal trends from bridged detail/turn summaries."
    )
    parser.add_argument("--bridged-detail-csv", required=True, help="bridged_detail.csv")
    parser.add_argument("--bridged-turn-summary-csv", required=True, help="bridged_turn_summary.csv")
    parser.add_argument(
        "--exact-output-match-csv",
        required=True,
        help="exact_output_match_by_turn.csv from scan_exact_output_matches.py",
    )
    parser.add_argument("--output", required=True, help="PNG output path")
    parser.add_argument(
        "--summary-output",
        help="Optional CSV path for the plotted average-by-turn summary.",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    detail_df = pd.read_csv(args.bridged_detail_csv)
    turn_df = pd.read_csv(args.bridged_turn_summary_csv)
    match_df = pd.read_csv(args.exact_output_match_csv)

    turn_df["benchmark"] = turn_df["source_csv"].map(_benchmark_from_source)
    detail_df["benchmark"] = detail_df["source_csv"].map(_benchmark_from_source)
    turn_df["case_key"] = turn_df["benchmark"] + ":" + turn_df["pair_label"]
    detail_df["case_key"] = detail_df["benchmark"] + ":" + detail_df["pair_label"]
    detail_df["turn_number"] = detail_df["turn_index"] + 1

    entropy_df = (
        detail_df[detail_df["layer"].isin([16, 31])]
        .groupby(["case_key", "benchmark", "pair_label", "turn_index", "turn_number"], as_index=False)
        .agg(
            mean_abs_l16_l31_entropy_delta=(
                "attention_entropy_delta",
                lambda values: values.abs().mean(),
            ),
            mean_l16_l31_entropy_delta=("attention_entropy_delta", "mean"),
        )
    )

    average_df = _build_average_df(turn_df, entropy_df, match_df)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path = Path(args.summary_output) if args.summary_output else output_path.with_name(
        f"{output_path.stem}_average_by_turn.csv"
    )
    average_df.to_csv(summary_path, index=False)

    _plot(turn_df, entropy_df, average_df, output_path)
    print(f"Wrote {output_path}")
    print(f"Wrote {summary_path}")


def _build_average_df(turn_df: pd.DataFrame, entropy_df: pd.DataFrame, match_df: pd.DataFrame) -> pd.DataFrame:
    average_turn = (
        turn_df.groupby(["turn_index", "turn_number"], as_index=False)
        .agg(
            mean_abs_punctuation_delta=("mean_abs_punctuation_delta", "mean"),
            mean_geometry_l2_distance=("mean_geometry_l2_distance", "mean"),
            cases=("case_key", "nunique"),
        )
    )
    average_entropy = (
        entropy_df.groupby(["turn_index", "turn_number"], as_index=False)
        .agg(
            mean_abs_l16_l31_entropy_delta=("mean_abs_l16_l31_entropy_delta", "mean"),
            mean_l16_l31_entropy_delta=("mean_l16_l31_entropy_delta", "mean"),
        )
    )
    behavior = (
        match_df[match_df["turn_index"].isin([1, 5, 9, 10, 11])]
        .groupby(["turn_index", "turn_number"], as_index=False)
        .agg(cases_behavior=("case_dir", "nunique"), exact_matches=("same_output", "sum"))
    )
    behavior["diverged_outputs"] = behavior["cases_behavior"] - behavior["exact_matches"]
    return (
        average_turn.merge(average_entropy, on=["turn_index", "turn_number"], how="outer")
        .merge(behavior, on=["turn_index", "turn_number"], how="left")
        .sort_values("turn_index", kind="stable")
    )


def _plot(
    turn_df: pd.DataFrame,
    entropy_df: pd.DataFrame,
    average_df: pd.DataFrame,
    output_path: Path,
) -> None:
    colors = {"punctuation": "#5b6c99", "delayed retrieval": "#b46a3c"}
    background = "#f8f5ef"
    fig, axes = plt.subplots(4, 1, figsize=(12, 12), sharex=True)
    fig.patch.set_facecolor(background)

    for ax in axes:
        ax.set_facecolor(background)
        ax.grid(axis="y", alpha=0.18)
        ax.axvspan(1.5, 6.5, color="#e6f4ea", alpha=0.35, zorder=0)
        ax.axvspan(10.5, 11.5, color="#fde2d5", alpha=0.72, zorder=0)
        ax.axvspan(11.5, 12.5, color="#fff0d9", alpha=0.55, zorder=0)
        for spine in ax.spines.values():
            spine.set_alpha(0.16)

    for (_, benchmark), group in turn_df.sort_values("turn_index").groupby(["case_key", "benchmark"]):
        axes[0].plot(
            group["turn_number"],
            group["mean_abs_punctuation_delta"],
            color=colors[benchmark],
            alpha=0.27,
            linewidth=1.2,
        )
        axes[1].plot(
            group["turn_number"],
            group["mean_geometry_l2_distance"],
            color=colors[benchmark],
            alpha=0.24,
            linewidth=1.2,
        )
    for (_, benchmark), group in entropy_df.sort_values("turn_index").groupby(["case_key", "benchmark"]):
        axes[2].plot(
            group["turn_number"],
            group["mean_abs_l16_l31_entropy_delta"],
            color=colors[benchmark],
            alpha=0.27,
            linewidth=1.2,
        )

    axes[0].plot(
        average_df["turn_number"],
        average_df["mean_abs_punctuation_delta"],
        color="#c44536",
        marker="o",
        linewidth=3,
        label="All-case average",
    )
    axes[1].plot(
        average_df["turn_number"],
        average_df["mean_geometry_l2_distance"],
        color="#1d4e89",
        marker="o",
        linewidth=3,
        label="All-case average",
    )
    axes[2].plot(
        average_df["turn_number"],
        average_df["mean_abs_l16_l31_entropy_delta"],
        color="#2a9d8f",
        marker="o",
        linewidth=3,
        label="All-case average",
    )
    axes[3].bar(
        average_df["turn_number"],
        average_df["diverged_outputs"].fillna(0),
        color="#6d597a",
        alpha=0.82,
        label="Different assistant output",
    )
    axes[3].bar(
        average_df["turn_number"],
        average_df["exact_matches"].fillna(0),
        bottom=average_df["diverged_outputs"].fillna(0),
        color="#d8c99b",
        alpha=0.95,
        label="Exact same assistant output",
    )

    axes[0].set_ylabel("Mean Abs\nPunctuation Delta")
    axes[1].set_ylabel("Mean Geometry\nL2 Distance")
    axes[2].set_ylabel("L16/L31 Mean Abs\nEntropy Delta")
    axes[3].set_ylabel("Cases")
    axes[3].set_xlabel("Turn Number")
    axes[0].set_title("Attention Shift")
    axes[1].set_title("Hidden-State Geometry Shift")
    axes[2].set_title("Mid/Late Head Entropy Redistribution")
    axes[3].set_title("Surface Output Divergence")

    for benchmark, color in colors.items():
        axes[0].plot([], [], color=color, alpha=0.55, linewidth=2, label=benchmark)
    axes[0].legend(loc="upper left", ncol=3, frameon=False)
    axes[3].legend(loc="upper left", ncol=2, frameon=False)

    turn_numbers = average_df["turn_number"].dropna().astype(int).tolist()
    axes[3].set_xticks(turn_numbers)
    axes[3].set_xticklabels([str(value) for value in turn_numbers])
    fig.suptitle("Combined Temporal Profile: Punctuation + Delayed Retrieval Benchmarks", fontsize=16, y=0.992)
    fig.text(
        0.5,
        0.012,
        "Green: pre-manipulation controls. Red: punctuation manipulation turn. Orange: following turn. Thin lines are individual cases; bold lines are averages.",
        ha="center",
        fontsize=10,
        color="#334",
    )
    fig.tight_layout(rect=(0, 0.03, 1, 0.975))
    fig.savefig(output_path, dpi=220, facecolor=fig.get_facecolor())


def _benchmark_from_source(source: str) -> str:
    if "punctuation_benchmark" in source:
        return "punctuation"
    return "delayed retrieval"


if __name__ == "__main__":
    main()
