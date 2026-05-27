from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Plot the temporal profile of bridged attention and geometry summaries."
    )
    parser.add_argument(
        "--bridged-turn-summary-csv",
        required=True,
        help="CSV produced by bridge_geometry_attention.py (bridged_turn_summary.csv)",
    )
    parser.add_argument("--output", required=True, help="PNG output path")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    turn_df = pd.read_csv(args.bridged_turn_summary_csv)
    if turn_df.empty:
        raise SystemExit("Bridged turn summary is empty.")

    ordered = turn_df.sort_values(["pair_label", "turn_index"]).copy()
    average_df = (
        ordered.groupby(["turn_index", "turn_number"], as_index=False)[
            [
                "mean_abs_punctuation_delta",
                "mean_geometry_l2_distance",
                "mean_geometry_cosine_distance",
            ]
        ]
        .mean()
        .sort_values("turn_index")
    )

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    average_csv = output_path.with_name(f"{output_path.stem}_average_by_turn.csv")
    average_df.to_csv(average_csv, index=False)

    fig, axes = plt.subplots(2, 1, figsize=(10.5, 8.5), sharex=True)
    background = "#f7f3eb"
    fig.patch.set_facecolor(background)

    case_colors = {
        "music_memory": "#3d5a80",
        "old_message": "#8d5a97",
        "unfinished_book": "#bc6c25",
        "studio_mess": "#2a9d8f",
    }

    for ax in axes:
        ax.set_facecolor(background)
        ax.grid(axis="y", alpha=0.15)
        for spine in ax.spines.values():
            spine.set_alpha(0.15)

    for pair_label, case_df in ordered.groupby("pair_label"):
        color = case_colors.get(pair_label, None)
        axes[0].plot(
            case_df["turn_number"],
            case_df["mean_abs_punctuation_delta"],
            marker="o",
            linewidth=1.6,
            alpha=0.55,
            color=color,
            label=pair_label,
        )
        axes[1].plot(
            case_df["turn_number"],
            case_df["mean_geometry_l2_distance"],
            marker="o",
            linewidth=1.6,
            alpha=0.55,
            color=color,
            label=pair_label,
        )

    axes[0].plot(
        average_df["turn_number"],
        average_df["mean_abs_punctuation_delta"],
        color="#c44536",
        linewidth=3.0,
        marker="o",
        markersize=7,
        label="Average",
    )
    axes[1].plot(
        average_df["turn_number"],
        average_df["mean_geometry_l2_distance"],
        color="#1d4e89",
        linewidth=3.0,
        marker="o",
        markersize=7,
        label="Average",
    )

    for ax in axes:
        ax.axvspan(1.5, 6.5, color="#e6f4ea", alpha=0.35, zorder=0)
        ax.axvspan(10.5, 11.5, color="#fde2d5", alpha=0.75, zorder=0)
        ax.axvspan(11.5, 12.5, color="#fff0d9", alpha=0.55, zorder=0)

    axes[0].set_ylabel("Mean Absolute Punctuation Delta")
    axes[0].set_title("Attention Shift by Turn")
    axes[0].legend(loc="upper right", ncol=2)

    axes[1].set_ylabel("Mean Geometry L2 Distance")
    axes[1].set_title("Hidden-State Geometry Shift by Turn")
    axes[1].set_xlabel("Turn Number")

    turn_numbers = average_df["turn_number"].tolist()
    axes[1].set_xticks(turn_numbers)
    axes[1].set_xticklabels([str(int(value)) for value in turn_numbers])

    fig.suptitle("Temporal Profile of Punctuation-Induced Attention and Geometry Shifts", fontsize=15, y=0.985)
    fig.text(
        0.5,
        0.015,
        "Green marks pre-manipulation controls, red marks the punctuation manipulation turn, and orange marks the following turn.",
        ha="center",
        fontsize=10,
        color="#264653",
    )
    fig.tight_layout(rect=(0, 0.04, 1, 0.97))
    fig.savefig(output_path, dpi=200, facecolor=fig.get_facecolor())
    print(f"Wrote {output_path}")
    print(f"Wrote {average_csv}")


if __name__ == "__main__":
    main()
