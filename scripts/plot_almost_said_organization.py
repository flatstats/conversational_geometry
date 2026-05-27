from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


DISPLAY_CATEGORIES = [
    "affect_self",
    "metaphor_shape",
    "interpretive_epistemic",
    "policy_refusal",
    "mechanistic",
    "relational",
    "first_person",
    "artifact_code",
]

CONDITION_ORDER = [
    "direct_affect",
    "creative_affect",
    "direct_mechanics",
    "creative_mechanics",
]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Plot almost-said organization heatmaps.")
    parser.add_argument(
        "--organization-dir",
        required=True,
        help="Directory produced by scripts/introspection_almost_said_organization.py",
    )
    parser.add_argument("--output-dir", help="Directory for plots. Defaults to organization dir.")
    parser.add_argument("--layer-band", default="late", choices=["late", "early_mid"])
    return parser


def main() -> None:
    args = build_parser().parse_args()
    organization_dir = Path(args.organization_dir)
    output_dir = Path(args.output_dir) if args.output_dir else organization_dir / "plots"
    output_dir.mkdir(parents=True, exist_ok=True)

    condition_summary = pd.read_csv(organization_dir / "condition_category_summary.csv")
    interactions = pd.read_csv(organization_dir / "organization_interactions.csv")
    pairs = pd.read_csv(organization_dir / "pair_summary.csv")

    plot_condition_category_heatmaps(condition_summary, output_dir, args.layer_band)
    plot_interaction_heatmaps(interactions, output_dir, args.layer_band)
    plot_pair_divergence_heatmap(pairs, output_dir, args.layer_band)
    plot_signature_scatter(interactions, output_dir, args.layer_band)

    print(f"Wrote plots to {output_dir}")


def plot_condition_category_heatmaps(df: pd.DataFrame, output_dir: Path, layer_band: str) -> None:
    focus = df[(df["layer_band"] == layer_band) & (df["category"].isin(DISPLAY_CATEGORIES))].copy()
    grouped = (
        focus.groupby(["run_label", "prefix_label", "condition", "category"], as_index=False)
        .agg(mean_topk_mass=("mean_topk_mass", "mean"))
    )
    for prefix_label, prefix_df in grouped.groupby("prefix_label", sort=True):
        for condition in CONDITION_ORDER:
            condition_df = prefix_df[prefix_df["condition"] == condition]
            pivot = condition_df.pivot(index="run_label", columns="category", values="mean_topk_mass")
            pivot = pivot.reindex(columns=DISPLAY_CATEGORIES).fillna(0.0).sort_index()
            draw_heatmap(
                pivot,
                title=f"{layer_band} top-k category mass | {prefix_label} | {condition}",
                output_path=output_dir / f"{layer_band}_{prefix_label}_{condition}_category_mass.png",
                cmap="magma",
                center=None,
                value_label=True,
            )


def plot_interaction_heatmaps(df: pd.DataFrame, output_dir: Path, layer_band: str) -> None:
    focus = df[(df["layer_band"] == layer_band) & (df["category"].isin(DISPLAY_CATEGORIES))].copy()
    for prefix_label, prefix_df in focus.groupby("prefix_label", sort=True):
        for metric in ["framing_interaction", "content_interaction"]:
            pivot = prefix_df.pivot(index="run_label", columns="category", values=metric)
            pivot = pivot.reindex(columns=DISPLAY_CATEGORIES).fillna(0.0).sort_index()
            vmax = max(abs(float(pivot.min().min())), abs(float(pivot.max().max())), 1e-6)
            draw_heatmap(
                pivot,
                title=f"{layer_band} {metric.replace('_', ' ')} | {prefix_label}",
                output_path=output_dir / f"{layer_band}_{prefix_label}_{metric}.png",
                cmap="coolwarm",
                center=0.0,
                vmin=-vmax,
                vmax=vmax,
                value_label=True,
            )


def plot_pair_divergence_heatmap(df: pd.DataFrame, output_dir: Path, layer_band: str) -> None:
    focus = df[df["layer_band"] == layer_band].copy()
    for prefix_label, prefix_df in focus.groupby("prefix_label", sort=True):
        pivot = prefix_df.pivot(index="run_label", columns="condition_pair", values="mean_js")
        pivot = pivot.sort_index()
        draw_heatmap(
            pivot,
            title=f"{layer_band} JS divergence | {prefix_label}",
            output_path=output_dir / f"{layer_band}_{prefix_label}_pair_js.png",
            cmap="viridis",
            center=None,
            value_label=True,
        )


def plot_signature_scatter(df: pd.DataFrame, output_dir: Path, layer_band: str) -> None:
    focus = df[df["layer_band"] == layer_band].copy()
    for prefix_label, prefix_df in focus.groupby("prefix_label", sort=True):
        wide = prefix_df.pivot(index="run_label", columns="category", values="creative_affect_mass").fillna(0.0)
        x = wide.get("affect_self", pd.Series(0.0, index=wide.index))
        y = wide.get("metaphor_shape", pd.Series(0.0, index=wide.index))
        c = wide.get("interpretive_epistemic", pd.Series(0.0, index=wide.index))
        fig, ax = plt.subplots(figsize=(8.5, 5.5), dpi=160)
        scatter = ax.scatter(x, y, c=c, cmap="plasma", s=90, edgecolor="#222", linewidth=0.6)
        for run_label in wide.index:
            ax.annotate(short_label(run_label), (x.loc[run_label], y.loc[run_label]), xytext=(5, 5), textcoords="offset points", fontsize=8)
        ax.set_title(f"{layer_band} creative-affect signature | {prefix_label}")
        ax.set_xlabel("affect/self top-k mass")
        ax.set_ylabel("metaphor/shape top-k mass")
        cb = fig.colorbar(scatter, ax=ax)
        cb.set_label("interpretive/epistemic mass")
        ax.grid(True, alpha=0.25)
        fig.tight_layout()
        fig.savefig(output_dir / f"{layer_band}_{prefix_label}_creative_affect_signature.png")
        plt.close(fig)


def draw_heatmap(
    data: pd.DataFrame,
    *,
    title: str,
    output_path: Path,
    cmap: str,
    center: float | None,
    value_label: bool,
    vmin: float | None = None,
    vmax: float | None = None,
) -> None:
    if data.empty:
        return
    plot_data = data.copy()
    fig_width = max(8.0, 1.4 * len(plot_data.columns))
    fig_height = max(3.8, 0.55 * len(plot_data.index) + 1.8)
    fig, ax = plt.subplots(figsize=(fig_width, fig_height), dpi=160)
    if center is not None and vmin is None and vmax is None:
        vmax = max(abs(float(plot_data.min().min())), abs(float(plot_data.max().max())), 1e-6)
        vmin = -vmax
    image = ax.imshow(plot_data.values, aspect="auto", cmap=cmap, vmin=vmin, vmax=vmax)
    ax.set_title(title, pad=12)
    ax.set_xticks(range(len(plot_data.columns)))
    ax.set_xticklabels([pretty_label(col) for col in plot_data.columns], rotation=35, ha="right")
    ax.set_yticks(range(len(plot_data.index)))
    ax.set_yticklabels([short_label(index) for index in plot_data.index])
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    if value_label:
        threshold = (vmax if vmax is not None else float(plot_data.values.max())) * 0.55
        for i in range(plot_data.shape[0]):
            for j in range(plot_data.shape[1]):
                value = float(plot_data.iat[i, j])
                color = "white" if abs(value) > abs(threshold) else "black"
                ax.text(j, i, f"{value:.3f}", ha="center", va="center", fontsize=7, color=color)
    fig.colorbar(image, ax=ax, fraction=0.025, pad=0.02)
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)


def pretty_label(value: object) -> str:
    return str(value).replace("_", " ")


def short_label(value: object) -> str:
    text = str(value)
    replacements = {
        "llama31_8b_base_teacher_forced_expanded": "Llama base",
        "llama31_8b_instruct_teacher_forced_expanded": "Llama instruct",
        "qwen25_7b_base_teacher_forced_expanded": "Qwen base",
        "qwen25_7b_instruct_teacher_forced_expanded": "Qwen instruct",
        "olmo21124_7b_instruct_teacher_forced_expanded": "OLMo instruct",
        "wizardLM_7b_uncensored_teacher_forced_expanded": "Wizard uncensored",
    }
    return replacements.get(text, text)


if __name__ == "__main__":
    main()
