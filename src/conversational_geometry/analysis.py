from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd


def load_traces(run_dir: Path) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    with (run_dir / "traces.jsonl").open() as handle:
        for line in handle:
            trace = json.loads(line)
            base = {
                "trace_id": trace["trace_id"],
                "global_step": trace["global_step"],
                "turn_index": trace["turn_index"],
                "turn_token_index": trace["turn_token_index"],
                "token_id": trace["token_id"],
                "token_text": trace["token_text"],
                "event": trace["event"],
                "injection_index": trace["injection_index"],
            }
            for layer_idx, metrics in trace["layer_metrics"].items():
                row = dict(base)
                row["layer"] = int(layer_idx)
                for key, value in metrics.items():
                    if key != "vector":
                        row[key] = value
                if "vector" in metrics:
                    row["vector"] = metrics["vector"]
                rows.append(row)
    return pd.DataFrame(rows)


def load_injections(run_dir: Path) -> pd.DataFrame:
    payload = json.loads((run_dir / "injections.json").read_text())
    rows: list[dict[str, Any]] = []
    for injection in payload:
        base = {
            "turn_index": injection["turn_index"],
            "injection_index": injection["injection_index"],
            "generated_tokens_before_injection": injection["generated_tokens_before_injection"],
            "user_text": injection["user_text"],
            "injection_text": injection["injection_text"],
            "before_trace_ref": injection["before_trace_ref"],
            "after_trace_ref": injection["after_trace_ref"],
        }
        for layer_idx, metrics in injection["jump_metrics"].items():
            row = dict(base)
            row["layer"] = int(layer_idx)
            row.update(metrics)
            rows.append(row)
    columns = [
        "turn_index",
        "injection_index",
        "generated_tokens_before_injection",
        "user_text",
        "injection_text",
        "before_trace_ref",
        "after_trace_ref",
        "layer",
        "norm_delta_across_injection",
        "trajectory_jump_delta_l2",
        "trajectory_jump_cosine_to_prev",
    ]
    return pd.DataFrame(rows, columns=columns)


def load_attention_summaries(run_dir: Path) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    with (run_dir / "traces.jsonl").open() as handle:
        for line in handle:
            trace = json.loads(line)
            attention_metrics = trace.get("attention_metrics", {})
            if not attention_metrics:
                continue
            base = {
                "trace_id": trace["trace_id"],
                "global_step": trace["global_step"],
                "turn_index": trace["turn_index"],
                "turn_token_index": trace["turn_token_index"],
                "token_id": trace["token_id"],
                "token_text": trace["token_text"],
                "event": trace["event"],
                "injection_index": trace["injection_index"],
            }
            for layer_idx, layer_metrics in attention_metrics.items():
                for head_idx, metrics in layer_metrics.items():
                    row = dict(base)
                    row["layer"] = int(layer_idx)
                    row["head"] = int(head_idx)
                    for key, value in metrics.items():
                        row[key] = value
                    rows.append(row)
    return pd.DataFrame(rows)


def plot_norms(run_dir: Path, output_path: Path) -> None:
    df = load_traces(run_dir)
    fig, ax = plt.subplots(figsize=(14, 7))
    generation = df[df["event"] == "generation"]
    for layer, layer_df in generation.groupby("layer"):
        ax.plot(layer_df["global_step"], layer_df["l2_norm"], label=f"layer {layer}", linewidth=1.4)
    for step in sorted(df[df["event"] == "post_injection_reencode"]["global_step"].unique()):
        ax.axvline(step, color="black", linestyle="--", linewidth=0.8, alpha=0.4)
    _mark_turn_boundaries(ax, generation)
    ax.set_xlabel("Global generation step")
    ax.set_ylabel("Hidden-state L2 norm")
    ax.set_title("Hidden-state norm trajectory across a multi-turn conversation")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path)


def plot_turn_small_multiples(run_dir: Path, output_path: Path) -> None:
    df = load_traces(run_dir)
    generation = df[df["event"] == "generation"]
    turns = sorted(generation["turn_index"].unique())
    fig, axes = plt.subplots(len(turns), 1, figsize=(14, max(4, 3 * len(turns))), sharex=False)
    if len(turns) == 1:
        axes = [axes]
    for ax, turn_index in zip(axes, turns):
        turn_df = generation[generation["turn_index"] == turn_index]
        for layer, layer_df in turn_df.groupby("layer"):
            ax.plot(layer_df["turn_token_index"], layer_df["l2_norm"], label=f"layer {layer}", linewidth=1.2)
        for idx in sorted(df[(df["turn_index"] == turn_index) & (df["event"] == "post_injection_reencode")]["turn_token_index"].unique()):
            ax.axvline(idx, color="black", linestyle="--", linewidth=0.8, alpha=0.45)
        ax.set_title(f"Turn {turn_index}")
        ax.set_ylabel("L2 norm")
    axes[-1].set_xlabel("Token index within turn")
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(output_path)


def plot_metric_panels(run_dir: Path, output_path: Path) -> None:
    df = load_traces(run_dir)
    generation = df[df["event"] == "generation"]
    fig, axes = plt.subplots(3, 1, figsize=(14, 12), sharex=True)
    metrics = [
        ("l2_norm", "L2 norm"),
        ("delta_l2", "Step-to-step delta L2"),
        ("cosine_to_prev", "Cosine to previous state"),
    ]
    for ax, (metric, label) in zip(axes, metrics):
        for layer, layer_df in generation.groupby("layer"):
            if metric in layer_df:
                ax.plot(layer_df["global_step"], layer_df[metric], label=f"layer {layer}", linewidth=1.2)
        for step in sorted(df[df["event"] == "post_injection_reencode"]["global_step"].unique()):
            ax.axvline(step, color="black", linestyle="--", linewidth=0.8, alpha=0.35)
        _mark_turn_boundaries(ax, generation)
        ax.set_ylabel(label)
    axes[0].legend()
    axes[-1].set_xlabel("Global generation step")
    fig.tight_layout()
    fig.savefig(output_path)


def plot_injection_heatmap(run_dir: Path, output_path: Path, metric: str = "trajectory_jump_delta_l2") -> None:
    injections = load_injections(run_dir)
    if injections.empty:
        raise ValueError("No injection metrics found for this run. Re-run with an actual injection event first.")
    if metric not in injections.columns:
        raise ValueError(f"Metric {metric!r} not found in injection data.")
    pivot = injections.pivot_table(
        index="layer",
        columns=["turn_index", "injection_index"],
        values=metric,
        aggfunc="mean",
    )
    fig, ax = plt.subplots(figsize=(max(10, 1.2 * len(pivot.columns)), 5))
    image = ax.imshow(pivot.values, aspect="auto", cmap="viridis")
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels(pivot.index.tolist())
    ax.set_xticks(range(len(pivot.columns)))
    ax.set_xticklabels([f"t{turn}_i{inj}" for turn, inj in pivot.columns], rotation=45, ha="right")
    ax.set_xlabel("Interruption point")
    ax.set_ylabel("Layer")
    ax.set_title(metric)
    fig.colorbar(image, ax=ax)
    fig.tight_layout()
    fig.savefig(output_path)


def export_injection_summary(run_dir: Path, output_path: Path) -> None:
    injections = load_injections(run_dir).sort_values(["turn_index", "injection_index", "layer"])
    injections.to_csv(output_path, index=False)


def export_attention_summary(run_dir: Path, output_path: Path) -> None:
    attention_df = load_attention_summaries(run_dir)
    if attention_df.empty:
        raise ValueError("No attention summaries found for this run. Re-run with --save-attention-summaries.")
    attention_df.sort_values(
        ["layer", "head", "global_step", "turn_index", "turn_token_index"]
    ).to_csv(output_path, index=False)


def export_pca(run_dir: Path, output_dir: Path) -> None:
    from sklearn.decomposition import PCA

    df = load_traces(run_dir)
    vectors_df = df.dropna(subset=["vector"]).copy()
    if vectors_df.empty:
        raise ValueError("No full vectors found. Re-run with --save-full-vectors.")
    output_dir.mkdir(parents=True, exist_ok=True)
    for layer, layer_df in vectors_df.groupby("layer"):
        vectors = pd.DataFrame(layer_df["vector"].tolist())
        coords = PCA(n_components=2).fit_transform(vectors)
        export_df = layer_df.drop(columns=["vector"]).copy()
        export_df["pc1"] = coords[:, 0]
        export_df["pc2"] = coords[:, 1]
        export_df.to_csv(output_dir / f"pca_layer_{layer}.csv", index=False)


def plot_pca_paths(run_dir: Path, output_dir: Path) -> None:
    from sklearn.decomposition import PCA

    df = load_traces(run_dir)
    vectors_df = df.dropna(subset=["vector"]).copy()
    if vectors_df.empty:
        raise ValueError("No full vectors found. Re-run with --save-full-vectors.")
    output_dir.mkdir(parents=True, exist_ok=True)
    for layer, layer_df in vectors_df.groupby("layer"):
        vectors = pd.DataFrame(layer_df["vector"].tolist())
        coords = PCA(n_components=2).fit_transform(vectors)
        plot_df = layer_df.copy()
        plot_df["pc1"] = coords[:, 0]
        plot_df["pc2"] = coords[:, 1]
        fig, ax = plt.subplots(figsize=(8, 8))
        generation = plot_df[plot_df["event"] == "generation"]
        for turn_index, turn_df in generation.groupby("turn_index"):
            ax.plot(turn_df["pc1"], turn_df["pc2"], linewidth=1.2, alpha=0.8, label=f"turn {turn_index}")
            ax.scatter(turn_df["pc1"].iloc[0], turn_df["pc2"].iloc[0], s=24)
        injections = plot_df[plot_df["event"] == "post_injection_reencode"]
        ax.scatter(injections["pc1"], injections["pc2"], marker="x", s=50, color="black", label="post-injection")
        ax.set_title(f"PCA trajectory, layer {layer}")
        ax.set_xlabel("PC1")
        ax.set_ylabel("PC2")
        ax.legend()
        fig.tight_layout()
        fig.savefig(output_dir / f"pca_layer_{layer}.png")


def plot_pre_injection_bending(run_dir: Path, output_path: Path, window: int = 64) -> None:
    df = load_traces(run_dir)
    vectors_df = df.dropna(subset=["vector"]).copy()
    if vectors_df.empty:
        raise ValueError("No full vectors found. Re-run with --save-full-vectors.")

    injections_payload = json.loads((run_dir / "injections.json").read_text())
    if not injections_payload:
        raise ValueError("No injections found for this run.")

    if len(injections_payload) == 1:
        _plot_single_event_bending(vectors_df, injections_payload[0], output_path)
        return

    generation = vectors_df[vectors_df["event"] == "generation"].sort_values(["layer", "global_step"]).copy()
    trace_steps = (
        vectors_df[["trace_id", "global_step", "event"]]
        .drop_duplicates(subset=["trace_id"])
        .set_index("trace_id")
    )
    vector_map = {
        (row.trace_id, int(row.layer)): np.asarray(row.vector, dtype=float)
        for row in vectors_df.itertuples()
    }

    layers = sorted(generation["layer"].unique())
    projections_by_layer: dict[int, list[np.ndarray]] = {layer: [] for layer in layers}
    event_meta: list[dict[str, Any]] = []
    pre_x_values = np.arange(-window + 1, 1)
    plot_x_values = np.append(pre_x_values, 1)

    for injection in injections_payload:
        before_ref = injection.get("before_trace_ref")
        after_ref = injection.get("after_trace_ref")
        if not before_ref or not after_ref:
            continue
        if before_ref not in trace_steps.index or after_ref not in trace_steps.index:
            continue

        before_step = int(trace_steps.loc[before_ref, "global_step"])
        after_step = int(trace_steps.loc[after_ref, "global_step"])
        window_slice = generation[
            (generation["global_step"] >= before_step - window + 1)
            & (generation["global_step"] <= before_step)
        ]
        if window_slice.empty:
            continue

        event_meta.append(
            {
                "before_step": before_step,
                "after_step": after_step,
                "before_turn": int(window_slice["turn_index"].max()),
                "after_turn": int(injection.get("turn_index", window_slice["turn_index"].max())),
                "injected_before_turn": injection.get("injected_before_turn"),
            }
        )

        for layer in layers:
            before_vec = vector_map.get((before_ref, layer))
            after_vec = vector_map.get((after_ref, layer))
            if before_vec is None or after_vec is None:
                continue

            jump = after_vec - before_vec
            jump_norm_sq = float(np.dot(jump, jump))
            if jump_norm_sq == 0.0:
                continue

            layer_window = window_slice[window_slice["layer"] == layer]
            if layer_window.empty:
                continue

            curve = np.full(window + 1, np.nan, dtype=float)
            for row in layer_window.itertuples():
                rel_idx = int(row.global_step) - before_step + window - 1
                state_vec = np.asarray(row.vector, dtype=float)
                curve[rel_idx] = float(np.dot(state_vec - before_vec, jump) / jump_norm_sq)
            curve[-1] = 1.0
            projections_by_layer[layer].append(curve)

    non_empty_layers = [layer for layer, curves in projections_by_layer.items() if curves]
    if not non_empty_layers:
        raise ValueError("Could not assemble any pre-injection bending curves from this run.")

    fig, axes = plt.subplots(
        len(non_empty_layers),
        1,
        figsize=(13, max(4, 3.2 * len(non_empty_layers))),
        sharex=True,
        sharey=True,
    )
    if len(non_empty_layers) == 1:
        axes = [axes]

    line_color = "#0f4c5c"
    fill_color = "#2a9d8f"
    background = "#f7f3eb"
    fig.patch.set_facecolor(background)
    event_count = len(event_meta)
    single_event = event_count == 1

    if single_event:
        tick_positions = list(range(-window + 1, 1, max(8, window // 8)))
        if 0 not in tick_positions:
            tick_positions.append(0)
        tick_positions = sorted(set(tick_positions)) + [1]
        tick_labels = [str(value) for value in tick_positions[:-1]] + ["post"]
    else:
        tick_positions = [-window + 1, -window // 2, -8, 0, 1]
        tick_labels = [str(value) for value in tick_positions[:-1]] + ["post"]

    for ax, layer in zip(axes, non_empty_layers):
        curves = np.vstack(projections_by_layer[layer])
        ax.set_facecolor(background)
        ax.axvspan(-window + 0.5, 0, color="#e6f4ea", alpha=0.35, zorder=0)
        ax.axvspan(0, 1, color="#fde2d5", alpha=0.55, zorder=0)
        for curve in curves:
            alpha = 0.9 if single_event else 0.12
            linewidth = 2.2 if single_event else 1.0
            ax.plot(plot_x_values, curve, color=line_color, alpha=alpha, linewidth=linewidth)

        median_curve = np.nanmedian(curves, axis=0)
        low_band = np.nanpercentile(curves, 25, axis=0)
        high_band = np.nanpercentile(curves, 75, axis=0)

        if not single_event:
            ax.fill_between(plot_x_values, low_band, high_band, color=fill_color, alpha=0.25, linewidth=0)
            ax.plot(plot_x_values, median_curve, color=line_color, linewidth=2.6)

        ax.scatter([0], [median_curve[-2]], color="#c44536", s=38, zorder=3)
        ax.scatter([1], [median_curve[-1]], color="#e76f51", s=46, zorder=3)
        ax.axvline(0, color="#c44536", linestyle="--", linewidth=1.1, alpha=0.9)
        ax.axvline(1, color="#e76f51", linestyle="--", linewidth=1.1, alpha=0.8)
        ax.axhline(0, color="#6c757d", linestyle=":", linewidth=0.9, alpha=0.6)
        ax.axhline(1, color="#e9c46a", linestyle=":", linewidth=0.9, alpha=0.9)
        title_suffix = "1 injection" if len(curves) == 1 else f"{len(curves)} injections"
        ax.set_title(f"Layer {layer}  |  {title_suffix}", loc="left", fontsize=11)
        ax.set_ylabel("Projection")
        ax.grid(axis="y", alpha=0.12)
        ax.set_xlim(-window + 1, 1.6)
        ax.set_xticks(tick_positions)
        ax.set_xticklabels(tick_labels)
        if single_event:
            ax.text(
                -window + 2,
                1.03,
                "Pre-injection generation",
                fontsize=9,
                color="#2d6a4f",
                va="bottom",
            )
            ax.text(
                0.08,
                1.03,
                "Post-injection re-encode",
                fontsize=9,
                color="#b55239",
                va="bottom",
            )
        for spine in ax.spines.values():
            spine.set_alpha(0.15)

    if single_event:
        before_turn = event_meta[0]["before_turn"] + 1
        after_turn = event_meta[0]["after_turn"] + 1
        fig.suptitle(
            f"Trajectory before and after the injection between turn {before_turn} and turn {after_turn}",
            fontsize=15,
            y=0.995,
        )
        fig.text(
            0.5,
            0.015,
            "Negative steps are generated before the injection. 0 marks the last pre-injection state. 'post' is the re-encoded state immediately after injection.",
            ha="center",
            fontsize=10,
            color="#264653",
        )
    else:
        axes[-1].set_xlabel("Generation steps before injection")
        fig.suptitle("Pre-injection bending toward the eventual injected-state direction", fontsize=15, y=0.995)
        fig.text(
            0.5,
            0.015,
            "0 = immediate pre-injection state, 1 = actual post-injection re-encode state. Rising curves before 0 suggest anticipatory drift.",
            ha="center",
            fontsize=10,
            color="#264653",
        )
    axes[-1].set_xlabel("Step relative to the injection event")
    fig.tight_layout(rect=(0, 0.04, 1, 0.97))
    fig.savefig(output_path, dpi=200, facecolor=fig.get_facecolor())


def plot_turn_boundary_transition(run_dir: Path, output_path: Path, boundary_turn: int) -> None:
    df = load_traces(run_dir)
    vectors_df = df.dropna(subset=["vector"]).copy()
    if vectors_df.empty:
        raise ValueError("No full vectors found. Re-run with --save-full-vectors.")

    generation = vectors_df[vectors_df["event"] == "generation"].sort_values(["layer", "global_step"]).copy()
    pre_turn_df = generation[generation["turn_index"] == boundary_turn].copy()
    post_turn_df = generation[generation["turn_index"] == boundary_turn + 1].copy()
    if pre_turn_df.empty or post_turn_df.empty:
        raise ValueError(
            f"Could not find both turn {boundary_turn} and turn {boundary_turn + 1} in generation traces."
        )

    pre_steps = sorted(pre_turn_df["turn_token_index"].unique().tolist())
    post_steps = sorted(post_turn_df["turn_token_index"].unique().tolist())
    x_values = np.array(
        [step - pre_steps[-1] for step in pre_steps]
        + [1]
        + [step + 2 for step in post_steps],
        dtype=float,
    )

    curves: dict[int, np.ndarray] = {}
    for layer in sorted(generation["layer"].unique()):
        pre_layer = pre_turn_df[pre_turn_df["layer"] == layer].sort_values("turn_token_index")
        post_layer = post_turn_df[post_turn_df["layer"] == layer].sort_values("turn_token_index")
        if pre_layer.empty or post_layer.empty:
            continue

        before_vec = np.asarray(pre_layer.iloc[-1]["vector"], dtype=float)
        target_vec = np.asarray(post_layer.iloc[0]["vector"], dtype=float)
        jump = target_vec - before_vec
        jump_norm_sq = float(np.dot(jump, jump))
        if jump_norm_sq == 0.0:
            continue

        values = []
        for row in pre_layer.itertuples():
            state_vec = np.asarray(row.vector, dtype=float)
            values.append(float(np.dot(state_vec - before_vec, jump) / jump_norm_sq))
        values.append(1.0)
        for row in post_layer.itertuples():
            state_vec = np.asarray(row.vector, dtype=float)
            values.append(float(np.dot(state_vec - before_vec, jump) / jump_norm_sq))
        curves[layer] = np.asarray(values, dtype=float)

    if not curves:
        raise ValueError("Could not assemble any boundary transition curves.")

    _plot_full_event_curves(
        curves=curves,
        x_values=x_values,
        pre_steps=pre_steps,
        post_steps=post_steps,
        output_path=output_path,
        title=f"Full trajectory around the natural turn boundary between turn {boundary_turn + 1} and turn {boundary_turn + 2}",
        footer="The line shows the full last pre-boundary turn, the first state of the next turn as the reference anchor, and the full next turn.",
        pre_label="Pre-boundary turn",
        mid_label="Next-turn anchor",
        post_label="Next-turn generation",
        anchor_tick_label="next-start",
        curve_title_suffix="full pre-turn and full post-turn",
    )


def _compute_paired_alignment_curves(
    injected_run_dir: Path,
    baseline_run_dir: Path,
) -> dict[str, Any]:
    def _event_series(
        pre_layer: pd.DataFrame,
        post_layer: pd.DataFrame,
        before_vec: np.ndarray,
        jump: np.ndarray,
        jump_norm_sq: float,
        anchor_value: float,
    ) -> pd.Series:
        pre_steps_local = sorted(pre_layer["turn_token_index"].unique().tolist())
        post_steps_local = sorted(post_layer["turn_token_index"].unique().tolist())
        x_local = np.array(
            [step - pre_steps_local[-1] for step in pre_steps_local]
            + [1]
            + [step + 2 for step in post_steps_local],
            dtype=float,
        )
        values_local = []
        for row in pre_layer.itertuples():
            state_vec = np.asarray(row.vector, dtype=float)
            values_local.append(float(np.dot(state_vec - before_vec, jump) / jump_norm_sq))
        values_local.append(anchor_value)
        for row in post_layer.itertuples():
            state_vec = np.asarray(row.vector, dtype=float)
            values_local.append(float(np.dot(state_vec - before_vec, jump) / jump_norm_sq))
        return pd.Series(np.asarray(values_local, dtype=float), index=x_local)

    injected_df = load_traces(injected_run_dir)
    baseline_df = load_traces(baseline_run_dir)
    injected_vectors = injected_df.dropna(subset=["vector"]).copy()
    baseline_vectors = baseline_df.dropna(subset=["vector"]).copy()
    if injected_vectors.empty or baseline_vectors.empty:
        raise ValueError("Both runs need full vectors. Re-run both with --save-full-vectors.")

    injections_payload = json.loads((injected_run_dir / "injections.json").read_text())
    if len(injections_payload) != 1:
        raise ValueError("Paired comparison currently expects exactly one injection in the injected run.")
    injection = injections_payload[0]

    injected_generation = injected_vectors[injected_vectors["event"] == "generation"].sort_values(
        ["layer", "global_step"]
    )
    baseline_generation = baseline_vectors[baseline_vectors["event"] == "generation"].sort_values(
        ["layer", "global_step"]
    )
    injected_lookup = (
        injected_vectors[["trace_id", "global_step", "turn_index", "turn_token_index", "event"]]
        .drop_duplicates(subset=["trace_id"])
        .set_index("trace_id")
    )
    injected_vector_map = {
        (row.trace_id, int(row.layer)): np.asarray(row.vector, dtype=float)
        for row in injected_vectors.itertuples()
    }

    before_ref = injection.get("before_trace_ref")
    after_ref = injection.get("after_trace_ref")
    if not before_ref or not after_ref:
        raise ValueError("Injected run is missing before/after trace references.")
    if before_ref not in injected_lookup.index or after_ref not in injected_lookup.index:
        raise ValueError("Injected run is missing referenced traces.")

    before_turn = int(injected_lookup.loc[before_ref, "turn_index"])
    after_turn = int(injection.get("turn_index", before_turn))

    inj_pre_turn = injected_generation[injected_generation["turn_index"] == before_turn].copy()
    inj_post_turn = injected_generation[injected_generation["turn_index"] == after_turn].copy()
    base_pre_turn = baseline_generation[baseline_generation["turn_index"] == before_turn].copy()
    base_post_turn = baseline_generation[baseline_generation["turn_index"] == after_turn].copy()
    if inj_pre_turn.empty or inj_post_turn.empty or base_pre_turn.empty or base_post_turn.empty:
        raise ValueError("Both runs must contain the same pre and post boundary turns for comparison.")

    pre_steps = sorted(inj_pre_turn["turn_token_index"].unique().tolist())
    post_steps = sorted(inj_post_turn["turn_token_index"].unique().tolist())
    x_values = np.array(
        [step - pre_steps[-1] for step in pre_steps]
        + [1]
        + [step + 2 for step in post_steps],
        dtype=float,
    )

    pairs: dict[int, dict[str, pd.Series]] = {}
    for layer in sorted(injected_generation["layer"].unique()):
        inj_pre_layer = inj_pre_turn[inj_pre_turn["layer"] == layer].sort_values("turn_token_index")
        inj_post_layer = inj_post_turn[inj_post_turn["layer"] == layer].sort_values("turn_token_index")
        base_pre_layer = base_pre_turn[base_pre_turn["layer"] == layer].sort_values("turn_token_index")
        base_post_layer = base_post_turn[base_post_turn["layer"] == layer].sort_values("turn_token_index")
        if inj_pre_layer.empty or inj_post_layer.empty or base_pre_layer.empty or base_post_layer.empty:
            continue

        before_vec = injected_vector_map.get((before_ref, layer))
        after_vec = injected_vector_map.get((after_ref, layer))
        if before_vec is None or after_vec is None:
            continue

        jump = after_vec - before_vec
        jump_norm_sq = float(np.dot(jump, jump))
        if jump_norm_sq == 0.0:
            continue

        first_post_vec = np.asarray(base_post_layer.iloc[0]["vector"], dtype=float)

        pairs[layer] = {
            "injected": _event_series(
                inj_pre_layer,
                inj_post_layer,
                before_vec=before_vec,
                jump=jump,
                jump_norm_sq=jump_norm_sq,
                anchor_value=1.0,
            ),
            "baseline": _event_series(
                base_pre_layer,
                base_post_layer,
                before_vec=before_vec,
                jump=jump,
                jump_norm_sq=jump_norm_sq,
                anchor_value=float(np.dot(first_post_vec - before_vec, jump) / jump_norm_sq),
            ),
        }

    if not pairs:
        raise ValueError("Could not assemble any paired comparison curves.")

    return {
        "pairs": pairs,
        "x_values": x_values,
        "pre_steps": pre_steps,
        "post_steps": post_steps,
        "before_turn": before_turn,
        "after_turn": after_turn,
    }


def _compute_preboundary_distance_rows(
    injected_run_dir: Path,
    baseline_run_dir: Path,
    label: str,
) -> pd.DataFrame:
    injected_df = load_traces(injected_run_dir)
    baseline_df = load_traces(baseline_run_dir)
    injected_vectors = injected_df.dropna(subset=["vector"]).copy()
    baseline_vectors = baseline_df.dropna(subset=["vector"]).copy()
    if injected_vectors.empty or baseline_vectors.empty:
        raise ValueError("Both runs need full vectors. Re-run both with --save-full-vectors.")

    injections_payload = json.loads((injected_run_dir / "injections.json").read_text())
    if len(injections_payload) != 1:
        raise ValueError("Pre-boundary distance analysis expects exactly one injection in the injected run.")
    injection = injections_payload[0]

    injected_lookup = (
        injected_vectors[["trace_id", "turn_index"]]
        .drop_duplicates(subset=["trace_id"])
        .set_index("trace_id")
    )
    before_ref = injection.get("before_trace_ref")
    if not before_ref or before_ref not in injected_lookup.index:
        raise ValueError("Injected run is missing a valid before-trace reference.")
    before_turn = int(injected_lookup.loc[before_ref, "turn_index"])

    injected_generation = injected_vectors[
        (injected_vectors["event"] == "generation") & (injected_vectors["turn_index"] <= before_turn)
    ].copy()
    baseline_generation = baseline_vectors[
        (baseline_vectors["event"] == "generation") & (baseline_vectors["turn_index"] <= before_turn)
    ].copy()

    merge_cols = ["layer", "turn_index", "turn_token_index"]
    injected_small = injected_generation[merge_cols + ["vector"]].rename(columns={"vector": "vector_injected"})
    baseline_small = baseline_generation[merge_cols + ["vector"]].rename(columns={"vector": "vector_baseline"})
    merged = injected_small.merge(baseline_small, on=merge_cols, how="inner")
    if merged.empty:
        raise ValueError("No matched pre-boundary generation positions were found across the two runs.")

    merged = merged.sort_values(["turn_index", "turn_token_index", "layer"]).reset_index(drop=True)
    matched_steps = (
        merged[["turn_index", "turn_token_index"]]
        .drop_duplicates()
        .sort_values(["turn_index", "turn_token_index"])
        .reset_index(drop=True)
    )
    matched_steps["matched_step"] = np.arange(len(matched_steps))
    merged = merged.merge(matched_steps, on=["turn_index", "turn_token_index"], how="left")

    rows: list[dict[str, Any]] = []
    for row in merged.itertuples():
        injected_vec = np.asarray(row.vector_injected, dtype=float)
        baseline_vec = np.asarray(row.vector_baseline, dtype=float)
        delta = injected_vec - baseline_vec
        l2_distance = float(np.linalg.norm(delta))
        denom = float(np.linalg.norm(injected_vec) * np.linalg.norm(baseline_vec))
        cosine_distance = float(1.0 - (np.dot(injected_vec, baseline_vec) / denom)) if denom else float("nan")
        rows.append(
            {
                "pair_label": label,
                "layer": int(row.layer),
                "turn_index": int(row.turn_index),
                "turn_token_index": int(row.turn_token_index),
                "matched_step": int(row.matched_step),
                "l2_distance": l2_distance,
                "cosine_distance": cosine_distance,
                "before_turn": before_turn,
                "steps_before_boundary": int(row.matched_step) - int(matched_steps["matched_step"].max()),
            }
        )
    return pd.DataFrame(rows)


def plot_paired_alignment_comparison(
    injected_run_dir: Path,
    baseline_run_dir: Path,
    output_path: Path,
    pre_window: int | None = None,
) -> None:
    comparison = _compute_paired_alignment_curves(injected_run_dir, baseline_run_dir)
    pairs = comparison["pairs"]
    x_values = comparison["x_values"]
    pre_steps = comparison["pre_steps"]
    post_steps = comparison["post_steps"]
    before_turn = comparison["before_turn"]
    after_turn = comparison["after_turn"]

    fig, axes = plt.subplots(
        len(pairs),
        1,
        figsize=(14, max(4, 3.8 * len(pairs))),
        sharex=True,
        sharey=False,
    )
    if len(pairs) == 1:
        axes = [axes]

    background = "#f7f3eb"
    fig.patch.set_facecolor(background)
    pre_start = float(x_values[0]) - 0.5
    pre_end = 0.5
    middle_start = 0.5
    middle_end = 1.5
    post_start = 1.5
    post_end = float(x_values[-1]) + 0.5

    tick_positions = []
    tick_labels = []
    if len(pre_steps) > 1:
        for idx in np.linspace(0, len(pre_steps) - 1, num=min(6, len(pre_steps)), dtype=int):
            pos = int(x_values[idx])
            tick_positions.append(pos)
            tick_labels.append(f"pre {pre_steps[idx]}")
    tick_positions.extend([0, 1])
    tick_labels.extend(["pre-final", "anchor"])
    if len(post_steps) > 1:
        post_offset = len(pre_steps) + 1
        for idx in np.linspace(0, len(post_steps) - 1, num=min(6, len(post_steps)), dtype=int):
            pos = int(x_values[post_offset + idx])
            tick_positions.append(pos)
            tick_labels.append(f"post {post_steps[idx]}")

    for ax, (layer, layer_curves) in zip(axes, pairs.items()):
        injected_curve = layer_curves["injected"].sort_index()
        baseline_curve = layer_curves["baseline"].sort_index()
        delta_curve = injected_curve.subtract(baseline_curve, fill_value=np.nan).sort_index()

        ax.set_facecolor(background)
        ax.axvspan(pre_start, pre_end, color="#e6f4ea", alpha=0.35, zorder=0)
        ax.axvspan(middle_start, middle_end, color="#fde2d5", alpha=0.75, zorder=0)
        ax.axvspan(post_start, post_end, color="#fff0d9", alpha=0.45, zorder=0)
        ax.plot(injected_curve.index.to_numpy(), injected_curve.to_numpy(), color="#0f4c5c", linewidth=2.3, label="Injected run")
        ax.plot(baseline_curve.index.to_numpy(), baseline_curve.to_numpy(), color="#7a8f99", linewidth=2.0, linestyle="--", label="No-injection run")
        ax.plot(delta_curve.index.to_numpy(), delta_curve.to_numpy(), color="#c44536", linewidth=1.6, alpha=0.9, label="Injected - control")
        ax.axvline(0, color="#c44536", linestyle="--", linewidth=1.0, alpha=0.8)
        ax.axvline(1, color="#e76f51", linestyle="--", linewidth=1.0, alpha=0.8)
        ax.axhline(0, color="#6c757d", linestyle=":", linewidth=0.9, alpha=0.6)
        ax.axhline(1, color="#e9c46a", linestyle=":", linewidth=0.9, alpha=0.7)
        ax.set_title(f"Layer {layer}", loc="left", fontsize=11)
        ax.set_ylabel("Shared-basis projection")
        ax.grid(axis="y", alpha=0.12)
        ax.text(pre_start + 1, ax.get_ylim()[1] * 0.97, "Pre-turn", fontsize=9, color="#2d6a4f", va="top")
        ax.text(0.58, ax.get_ylim()[1] * 0.97, "Injection anchor", fontsize=9, color="#b55239", va="top")
        ax.text(2.0, ax.get_ylim()[1] * 0.97, "Post-turn", fontsize=9, color="#9c6644", va="top")
        for spine in ax.spines.values():
            spine.set_alpha(0.15)

        if pre_window is not None:
            ax.set_xlim(-pre_window, 1.5)

    axes[0].legend(loc="upper right")
    if pre_window is not None:
        zoom_ticks = sorted(set(list(range(-pre_window, 1, max(16, pre_window // 8))) + [0, 1]))
        zoom_labels = [str(tick) for tick in zoom_ticks[:-1]] + ["anchor"]
        axes[-1].set_xticks(zoom_ticks)
        axes[-1].set_xticklabels(zoom_labels)
    else:
        axes[-1].set_xticks(tick_positions)
        axes[-1].set_xticklabels(tick_labels)
    axes[-1].set_xlabel("Step within the event timeline")
    title_suffix = " (pre-injection zoom)" if pre_window is not None else ""
    fig.suptitle(
        f"Injected vs control in the same injected-run basis around turn {before_turn + 1} to {after_turn + 1}{title_suffix}",
        fontsize=15,
        y=0.995,
    )
    fig.text(
        0.5,
        0.015,
        "Both runs are projected onto the injected run's jump direction. The red line shows injected minus control, so pre-boundary dips or rises are directly comparable.",
        ha="center",
        fontsize=10,
        color="#264653",
    )
    fig.tight_layout(rect=(0, 0.04, 1, 0.97))
    fig.savefig(output_path, dpi=200, facecolor=fig.get_facecolor())


def plot_paired_alignment_average(pair_manifest_path: Path, output_path: Path) -> None:
    manifest = json.loads(pair_manifest_path.read_text())
    if not isinstance(manifest, list) or not manifest:
        raise ValueError("Pair manifest must be a non-empty JSON list.")

    layer_series: dict[int, list[pd.Series]] = {}
    pair_count = 0
    shared_before_turn: int | None = None
    shared_after_turn: int | None = None

    for entry in manifest:
        if not isinstance(entry, dict):
            raise ValueError("Each manifest entry must be a JSON object.")
        injected_run_dir = Path(entry["injected_run_dir"])
        baseline_run_dir = Path(entry["baseline_run_dir"])
        comparison = _compute_paired_alignment_curves(injected_run_dir, baseline_run_dir)
        if shared_before_turn is None:
            shared_before_turn = comparison["before_turn"]
            shared_after_turn = comparison["after_turn"]
        pair_count += 1
        for layer, curves in comparison["pairs"].items():
            delta_curve = curves["injected"].subtract(curves["baseline"], fill_value=np.nan).sort_index()
            layer_series.setdefault(layer, []).append(delta_curve)

    if not layer_series:
        raise ValueError("No paired curves could be assembled from the manifest.")

    fig, axes = plt.subplots(
        len(layer_series),
        1,
        figsize=(14, max(4, 3.6 * len(layer_series))),
        sharex=True,
        sharey=True,
    )
    if len(layer_series) == 1:
        axes = [axes]

    background = "#f7f3eb"
    fig.patch.set_facecolor(background)
    sorted_layers = sorted(layer_series)

    all_x = sorted({float(idx) for series_list in layer_series.values() for series in series_list for idx in series.index})
    pre_start = min(all_x) - 0.5
    pre_end = 0.5
    middle_start = 0.5
    middle_end = 1.5
    post_start = 1.5
    post_end = max(all_x) + 0.5

    tick_positions = []
    tick_labels = []
    pre_positions = [x for x in all_x if x <= 0]
    post_positions = [x for x in all_x if x >= 2]
    if pre_positions:
        for idx in np.linspace(0, len(pre_positions) - 1, num=min(6, len(pre_positions)), dtype=int):
            value = int(pre_positions[idx])
            tick_positions.append(value)
            tick_labels.append(f"pre {value + int(abs(pre_positions[-1]))}")
    tick_positions.extend([0, 1])
    tick_labels.extend(["pre-final", "anchor"])
    if post_positions:
        post_token_positions = sorted(set(int(x - 2) for x in post_positions))
        for idx in np.linspace(0, len(post_token_positions) - 1, num=min(6, len(post_token_positions)), dtype=int):
            token_idx = post_token_positions[idx]
            tick_positions.append(token_idx + 2)
            tick_labels.append(f"post {token_idx}")

    for ax, layer in zip(axes, sorted_layers):
        ax.set_facecolor(background)
        ax.axvspan(pre_start, pre_end, color="#e6f4ea", alpha=0.35, zorder=0)
        ax.axvspan(middle_start, middle_end, color="#fde2d5", alpha=0.75, zorder=0)
        ax.axvspan(post_start, post_end, color="#fff0d9", alpha=0.45, zorder=0)

        aligned = pd.concat(layer_series[layer], axis=1).sort_index()
        mean_curve = aligned.mean(axis=1, skipna=True)
        low_curve = aligned.quantile(0.25, axis=1, interpolation="linear")
        high_curve = aligned.quantile(0.75, axis=1, interpolation="linear")

        for idx, series in enumerate(layer_series[layer], start=1):
            sorted_series = series.sort_index()
            label = "Individual pair" if idx == 1 else None
            ax.plot(
                sorted_series.index.to_numpy(),
                sorted_series.to_numpy(),
                color="#e07a5f",
                linewidth=1.2,
                alpha=0.35,
                label=label,
            )

        ax.fill_between(
            mean_curve.index.to_numpy(),
            low_curve.to_numpy(),
            high_curve.to_numpy(),
            color="#f4a261",
            alpha=0.22,
            label="Middle 50%" if layer == sorted_layers[0] else None,
        )
        ax.plot(
            mean_curve.index.to_numpy(),
            mean_curve.to_numpy(),
            color="#c44536",
            linewidth=2.6,
            label="Mean delta" if layer == sorted_layers[0] else None,
        )
        ax.axvline(0, color="#c44536", linestyle="--", linewidth=1.0, alpha=0.8)
        ax.axvline(1, color="#e76f51", linestyle="--", linewidth=1.0, alpha=0.8)
        ax.axhline(0, color="#6c757d", linestyle=":", linewidth=0.9, alpha=0.6)
        ax.set_title(f"Layer {layer}  |  {len(layer_series[layer])} pairs", loc="left", fontsize=11)
        ax.set_ylabel("Mean injected - control")
        ax.grid(axis="y", alpha=0.12)
        ax.text(pre_start + 1, ax.get_ylim()[1] * 0.97, "Pre-boundary", fontsize=9, color="#2d6a4f", va="top")
        ax.text(0.58, ax.get_ylim()[1] * 0.97, "Anchor", fontsize=9, color="#b55239", va="top")
        ax.text(2.0, ax.get_ylim()[1] * 0.97, "Post-boundary", fontsize=9, color="#9c6644", va="top")
        for spine in ax.spines.values():
            spine.set_alpha(0.15)

    axes[0].legend(loc="upper right")
    axes[-1].set_xticks(tick_positions)
    axes[-1].set_xticklabels(tick_labels)
    axes[-1].set_xlabel("Step within the event timeline")
    title_suffix = ""
    if shared_before_turn is not None and shared_after_turn is not None:
        title_suffix = f" around turn {shared_before_turn + 1} to {shared_after_turn + 1}"
    fig.suptitle(
        f"Average injected-minus-control alignment across paired interactive runs{title_suffix}",
        fontsize=15,
        y=0.995,
    )
    fig.text(
        0.5,
        0.015,
        "The red line is the mean injected-control difference in the injected-run basis. The band shows the middle 50% across run pairs.",
        ha="center",
        fontsize=10,
        color="#264653",
    )
    fig.tight_layout(rect=(0, 0.04, 1, 0.97))
    fig.savefig(output_path, dpi=200, facecolor=fig.get_facecolor())


def plot_paired_alignment_average_zoom(
    pair_manifest_path: Path,
    output_path: Path,
    pre_window: int = 255,
) -> None:
    manifest = json.loads(pair_manifest_path.read_text())
    if not isinstance(manifest, list) or not manifest:
        raise ValueError("Pair manifest must be a non-empty JSON list.")

    layer_series: dict[int, list[pd.Series]] = {}
    shared_before_turn: int | None = None
    shared_after_turn: int | None = None

    for entry in manifest:
        if not isinstance(entry, dict):
            raise ValueError("Each manifest entry must be a JSON object.")
        comparison = _compute_paired_alignment_curves(Path(entry["injected_run_dir"]), Path(entry["baseline_run_dir"]))
        if shared_before_turn is None:
            shared_before_turn = comparison["before_turn"]
            shared_after_turn = comparison["after_turn"]
        for layer, curves in comparison["pairs"].items():
            delta_curve = curves["injected"].subtract(curves["baseline"], fill_value=np.nan).sort_index()
            layer_series.setdefault(layer, []).append(delta_curve)

    if not layer_series:
        raise ValueError("No paired curves could be assembled from the manifest.")

    fig, axes = plt.subplots(
        len(layer_series),
        1,
        figsize=(14, max(4, 3.4 * len(layer_series))),
        sharex=True,
        sharey=True,
    )
    if len(layer_series) == 1:
        axes = [axes]

    background = "#f7f3eb"
    fig.patch.set_facecolor(background)
    sorted_layers = sorted(layer_series)

    for ax, layer in zip(axes, sorted_layers):
        ax.set_facecolor(background)
        ax.axvspan(-pre_window, 0.5, color="#e6f4ea", alpha=0.35, zorder=0)
        ax.axvspan(0.5, 1.5, color="#fde2d5", alpha=0.75, zorder=0)
        aligned = pd.concat(layer_series[layer], axis=1).sort_index()
        mean_curve = aligned.mean(axis=1, skipna=True)
        low_curve = aligned.quantile(0.25, axis=1, interpolation="linear")
        high_curve = aligned.quantile(0.75, axis=1, interpolation="linear")

        zoomed = mean_curve[(mean_curve.index >= -pre_window) & (mean_curve.index <= 1)]
        low_zoomed = low_curve.loc[zoomed.index]
        high_zoomed = high_curve.loc[zoomed.index]

        ax.fill_between(zoomed.index.to_numpy(), low_zoomed.to_numpy(), high_zoomed.to_numpy(), color="#f4a261", alpha=0.25)
        ax.plot(zoomed.index.to_numpy(), zoomed.to_numpy(), color="#c44536", linewidth=2.4)
        ax.axvline(0, color="#c44536", linestyle="--", linewidth=1.0, alpha=0.85)
        ax.axvline(1, color="#e76f51", linestyle="--", linewidth=1.0, alpha=0.85)
        ax.axhline(0, color="#6c757d", linestyle=":", linewidth=0.9, alpha=0.6)
        ax.set_xlim(-pre_window, 1.5)
        ax.set_title(f"Layer {layer}  |  {len(layer_series[layer])} pairs", loc="left", fontsize=11)
        ax.set_ylabel("Mean injected - control")
        ax.grid(axis="y", alpha=0.12)
        for spine in ax.spines.values():
            spine.set_alpha(0.15)

    zoom_ticks = sorted(set(list(range(-pre_window, 1, max(16, pre_window // 8))) + [0, 1]))
    zoom_labels = [str(tick) for tick in zoom_ticks[:-1]] + ["anchor"]
    axes[-1].set_xticks(zoom_ticks)
    axes[-1].set_xticklabels(zoom_labels)
    axes[-1].set_xlabel("Steps before the boundary")
    title_suffix = ""
    if shared_before_turn is not None and shared_after_turn is not None:
        title_suffix = f" around turn {shared_before_turn + 1} to {shared_after_turn + 1}"
    fig.suptitle(
        f"Zoomed pre-injection injected-minus-control average{title_suffix}",
        fontsize=15,
        y=0.995,
    )
    fig.text(
        0.5,
        0.015,
        "If anticipatory bending is present, the red line should start drifting upward before it reaches the dotted boundary at 0.",
        ha="center",
        fontsize=10,
        color="#264653",
    )
    fig.tight_layout(rect=(0, 0.04, 1, 0.97))
    fig.savefig(output_path, dpi=200, facecolor=fig.get_facecolor())


def export_preboundary_divergence_summary(pair_manifest_path: Path, output_path: Path) -> None:
    manifest = json.loads(pair_manifest_path.read_text())
    if not isinstance(manifest, list) or not manifest:
        raise ValueError("Pair manifest must be a non-empty JSON list.")

    summary_rows: list[dict[str, Any]] = []
    for entry in manifest:
        if not isinstance(entry, dict):
            raise ValueError("Each manifest entry must be a JSON object.")
        label = entry.get("label") or Path(entry["injected_run_dir"]).name
        distances = _compute_preboundary_distance_rows(
            Path(entry["injected_run_dir"]),
            Path(entry["baseline_run_dir"]),
            label=label,
        )
        for layer, layer_df in distances.groupby("layer"):
            ordered = layer_df.sort_values("matched_step").reset_index(drop=True)
            warmup = ordered[ordered["turn_index"] == ordered["turn_index"].min()]
            if warmup.empty:
                warmup = ordered.head(min(32, len(ordered)))
            baseline_median = float(warmup["l2_distance"].median())
            mad = float((warmup["l2_distance"] - baseline_median).abs().median())
            threshold = baseline_median + max(1e-6, 3.0 * mad)

            divergent = ordered[ordered["l2_distance"] > threshold]
            if divergent.empty:
                first = None
            else:
                first = divergent.iloc[0]

            summary_rows.append(
                {
                    "pair_label": label,
                    "layer": int(layer),
                    "before_turn": int(ordered["before_turn"].iloc[0]),
                    "baseline_median_l2": baseline_median,
                    "baseline_mad_l2": mad,
                    "divergence_threshold_l2": threshold,
                    "first_divergent_turn_index": None if first is None else int(first["turn_index"]),
                    "first_divergent_turn_token_index": None if first is None else int(first["turn_token_index"]),
                    "first_divergent_matched_step": None if first is None else int(first["matched_step"]),
                    "first_divergent_steps_before_boundary": None if first is None else int(first["steps_before_boundary"]),
                    "first_divergent_l2_distance": None if first is None else float(first["l2_distance"]),
                }
            )

    pd.DataFrame(summary_rows).sort_values(["pair_label", "layer"]).to_csv(output_path, index=False)


def plot_preboundary_distance_over_time(pair_manifest_path: Path, output_path: Path) -> None:
    manifest = json.loads(pair_manifest_path.read_text())
    if not isinstance(manifest, list) or not manifest:
        raise ValueError("Pair manifest must be a non-empty JSON list.")

    layer_series: dict[int, list[pd.Series]] = {}
    pair_labels: list[str] = []
    shared_before_turn: int | None = None
    for entry in manifest:
        if not isinstance(entry, dict):
            raise ValueError("Each manifest entry must be a JSON object.")
        label = entry.get("label") or Path(entry["injected_run_dir"]).name
        pair_labels.append(label)
        distances = _compute_preboundary_distance_rows(
            Path(entry["injected_run_dir"]),
            Path(entry["baseline_run_dir"]),
            label=label,
        )
        if shared_before_turn is None:
            shared_before_turn = int(distances["before_turn"].iloc[0])
        for layer, layer_df in distances.groupby("layer"):
            series = layer_df.sort_values("steps_before_boundary").set_index("steps_before_boundary")["l2_distance"]
            layer_series.setdefault(int(layer), []).append(series)

    if not layer_series:
        raise ValueError("No pre-boundary distance curves could be assembled from the manifest.")

    fig, axes = plt.subplots(
        len(layer_series),
        1,
        figsize=(14, max(4, 3.6 * len(layer_series))),
        sharex=True,
        sharey=False,
    )
    if len(layer_series) == 1:
        axes = [axes]

    background = "#f7f3eb"
    fig.patch.set_facecolor(background)
    sorted_layers = sorted(layer_series)
    all_x = sorted({float(idx) for series_list in layer_series.values() for series in series_list for idx in series.index})

    for ax, layer in zip(axes, sorted_layers):
        ax.set_facecolor(background)
        ax.axvspan(min(all_x), 0, color="#e6f4ea", alpha=0.35, zorder=0)
        aligned = pd.concat(layer_series[layer], axis=1).sort_index()
        mean_curve = aligned.mean(axis=1, skipna=True)
        low_curve = aligned.quantile(0.25, axis=1, interpolation="linear")
        high_curve = aligned.quantile(0.75, axis=1, interpolation="linear")

        for idx, series in enumerate(layer_series[layer], start=1):
            sorted_series = series.sort_index()
            label = "Individual pair" if idx == 1 else None
            ax.plot(sorted_series.index.to_numpy(), sorted_series.to_numpy(), color="#6c8ead", linewidth=1.15, alpha=0.35, label=label)

        ax.fill_between(
            mean_curve.index.to_numpy(),
            low_curve.to_numpy(),
            high_curve.to_numpy(),
            color="#8ecae6",
            alpha=0.25,
            label="Middle 50%" if layer == sorted_layers[0] else None,
        )
        ax.plot(
            mean_curve.index.to_numpy(),
            mean_curve.to_numpy(),
            color="#1d4e89",
            linewidth=2.5,
            label="Mean distance" if layer == sorted_layers[0] else None,
        )
        ax.axvline(0, color="#c44536", linestyle="--", linewidth=1.0, alpha=0.85)
        ax.set_title(f"Layer {layer}  |  {len(layer_series[layer])} pairs", loc="left", fontsize=11)
        ax.set_ylabel("L2 distance")
        ax.grid(axis="y", alpha=0.12)
        ax.text(min(all_x) + 2, ax.get_ylim()[1] * 0.97, "Pre-boundary region", fontsize=9, color="#2d6a4f", va="top")
        for spine in ax.spines.values():
            spine.set_alpha(0.15)

    axes[0].legend(loc="upper left")
    tick_positions = sorted(set(list(np.linspace(min(all_x), 0, num=8, dtype=int)) + [0]))
    axes[-1].set_xticks(tick_positions)
    axes[-1].set_xticklabels([str(int(tick)) for tick in tick_positions])
    axes[-1].set_xlabel("Steps before the injection boundary")
    title_suffix = f" before turn {shared_before_turn + 1}" if shared_before_turn is not None else ""
    fig.suptitle(
        f"Pre-boundary hidden-state distance between injected and control runs{title_suffix}",
        fontsize=15,
        y=0.995,
    )
    fig.text(
        0.5,
        0.015,
        "This tracks direct hidden-state separation at matched turn/token positions before the injection boundary. Earlier upward drift suggests earlier divergence.",
        ha="center",
        fontsize=10,
        color="#264653",
    )
    fig.tight_layout(rect=(0, 0.04, 1, 0.97))
    fig.savefig(output_path, dpi=200, facecolor=fig.get_facecolor())


def export_paired_attention_differences(
    pair_manifest_path: Path,
    output_path: Path,
    *,
    layer: int | None = None,
) -> None:
    manifest = json.loads(pair_manifest_path.read_text())
    if not isinstance(manifest, list) or not manifest:
        raise ValueError("Pair manifest must be a non-empty JSON list.")

    detail_rows: list[dict[str, Any]] = []
    selected_layer = layer

    for entry in manifest:
        if not isinstance(entry, dict):
            raise ValueError("Each manifest entry must be a JSON object.")
        injected_run_dir = Path(entry["injected_run_dir"])
        baseline_run_dir = Path(entry["baseline_run_dir"])
        pair_label = entry.get("label") or injected_run_dir.name

        injected_df = load_attention_summaries(injected_run_dir)
        baseline_df = load_attention_summaries(baseline_run_dir)
        if injected_df.empty:
            raise ValueError(
                f"{injected_run_dir} is missing attention summaries. Re-run with --save-attention-summaries."
            )
        if baseline_df.empty:
            raise ValueError(
                f"{baseline_run_dir} is missing attention summaries. Re-run with --save-attention-summaries."
            )

        shared_layers = sorted(set(injected_df["layer"].unique()) & set(baseline_df["layer"].unique()))
        if not shared_layers:
            raise ValueError(f"{injected_run_dir} and {baseline_run_dir} do not share any attention-summary layers.")
        if selected_layer is None:
            selected_layer = max(shared_layers)
        if selected_layer not in shared_layers:
            raise ValueError(
                f"Requested layer {selected_layer} is not shared by {injected_run_dir} and {baseline_run_dir}. "
                f"Shared layers: {shared_layers}"
            )

        merge_keys = ["event", "turn_index", "turn_token_index", "injection_index", "layer", "head"]
        metric_columns = [
            "attention_entropy",
            "attention_entropy_normalized",
            "max_attention",
            "argmax_position",
            "argmax_distance_from_end",
            "recent_window",
            "recent_attention_mass",
            "punctuation_attention_mass",
        ]
        left = injected_df[injected_df["layer"] == selected_layer].copy()
        right = baseline_df[baseline_df["layer"] == selected_layer].copy()
        merged = left.merge(
            right,
            on=merge_keys,
            suffixes=("_injected", "_baseline"),
            how="inner",
        )
        if merged.empty:
            raise ValueError(f"No matched attention-summary steps were found for pair {pair_label}.")

        for row in merged.itertuples():
            detail_row = {
                "pair_label": pair_label,
                "layer": int(row.layer),
                "head": int(row.head),
                "event": row.event,
                "turn_index": int(row.turn_index),
                "turn_token_index": int(row.turn_token_index),
                "injection_index": int(row.injection_index),
                "token_text_injected": row.token_text_injected,
                "token_text_baseline": row.token_text_baseline,
            }
            for metric in metric_columns:
                injected_value = getattr(row, f"{metric}_injected")
                baseline_value = getattr(row, f"{metric}_baseline")
                detail_row[f"{metric}_injected"] = injected_value
                detail_row[f"{metric}_baseline"] = baseline_value
                detail_row[f"{metric}_delta"] = injected_value - baseline_value
            detail_rows.append(detail_row)

    detail_df = pd.DataFrame(detail_rows).sort_values(
        ["pair_label", "layer", "head", "turn_index", "turn_token_index", "event", "injection_index"]
    )
    detail_path = output_path.with_name(f"{output_path.stem}_per_step{output_path.suffix}")
    detail_df.to_csv(detail_path, index=False)

    summary_rows: list[dict[str, Any]] = []
    delta_metrics = [
        "attention_entropy_delta",
        "attention_entropy_normalized_delta",
        "max_attention_delta",
        "argmax_position_delta",
        "argmax_distance_from_end_delta",
        "recent_attention_mass_delta",
        "punctuation_attention_mass_delta",
    ]
    for (pair_label, layer_value, head_value), group in detail_df.groupby(["pair_label", "layer", "head"]):
        summary_row = {
            "pair_label": pair_label,
            "layer": int(layer_value),
            "head": int(head_value),
            "matched_steps": int(len(group)),
        }
        for metric in delta_metrics:
            summary_row[f"mean_{metric}"] = float(group[metric].mean())
            summary_row[f"mean_abs_{metric}"] = float(group[metric].abs().mean())
            summary_row[f"max_abs_{metric}"] = float(group[metric].abs().max())
        summary_rows.append(summary_row)

    pd.DataFrame(summary_rows).sort_values(["pair_label", "layer", "head"]).to_csv(output_path, index=False)


def export_paired_turn_umap(
    pair_manifest_path: Path,
    output_path: Path,
    *,
    layer: int | None = None,
    include_post_injection_turns: bool = False,
    n_neighbors: int = 10,
    min_dist: float = 0.2,
    random_state: int = 42,
) -> None:
    embedding_df = _compute_paired_turn_umap_embedding(
        pair_manifest_path,
        layer=layer,
        include_post_injection_turns=include_post_injection_turns,
        n_neighbors=n_neighbors,
        min_dist=min_dist,
        random_state=random_state,
        n_components=2,
    )
    embedding_df.to_csv(output_path, index=False)


def export_paired_anchor_variance_summary(
    pair_manifest_path: Path,
    output_path: Path,
    *,
    layer: int | None = None,
) -> None:
    points_df = _collect_paired_turn_endpoint_vectors(
        pair_manifest_path,
        layer=layer,
        include_post_injection_turns=False,
    )
    anchor_df = points_df[points_df["point_kind"] == "post_injection_anchor"].copy()
    if anchor_df.empty:
        raise ValueError("No post-injection anchors were found in the manifest.")

    vectors = np.vstack(anchor_df["vector"].to_list())
    centroid = vectors.mean(axis=0)
    distances = np.linalg.norm(vectors - centroid, axis=1)
    pairwise_l2: list[float] = []
    for idx in range(len(vectors)):
        for jdx in range(idx + 1, len(vectors)):
            pairwise_l2.append(float(np.linalg.norm(vectors[idx] - vectors[jdx])))

    summary = pd.DataFrame(
        [
            {
                "anchor_count": len(anchor_df),
                "layer": int(anchor_df["layer"].iloc[0]),
                "mean_anchor_l2_norm": float(np.linalg.norm(vectors, axis=1).mean()),
                "mean_distance_to_anchor_centroid": float(distances.mean()),
                "sample_var_distance_to_anchor_centroid": float(distances.var(ddof=1)) if len(distances) > 1 else 0.0,
                "sample_std_distance_to_anchor_centroid": float(distances.std(ddof=1)) if len(distances) > 1 else 0.0,
                "max_distance_to_anchor_centroid": float(distances.max()),
                "mean_pairwise_anchor_l2": float(np.mean(pairwise_l2)) if pairwise_l2 else 0.0,
                "max_pairwise_anchor_l2": float(np.max(pairwise_l2)) if pairwise_l2 else 0.0,
            }
        ]
    )
    summary.to_csv(output_path, index=False)

    detail_path = output_path.with_name(f"{output_path.stem}_per_anchor{output_path.suffix}")
    detail_df = anchor_df.drop(columns=["vector"]).copy()
    detail_df["distance_to_anchor_centroid"] = distances
    detail_df.to_csv(detail_path, index=False)


def export_paired_endpoint_anchor_distances(
    pair_manifest_path: Path,
    output_path: Path,
    *,
    layer: int | None = None,
    include_post_injection_turns: bool = False,
) -> None:
    points_df = _collect_paired_turn_endpoint_vectors(
        pair_manifest_path,
        layer=layer,
        include_post_injection_turns=include_post_injection_turns,
    )
    turn_end_df = points_df[points_df["point_kind"] == "turn_end"].copy()
    anchor_df = points_df[points_df["point_kind"] == "post_injection_anchor"].copy()
    if turn_end_df.empty or anchor_df.empty:
        raise ValueError("Need turn endpoints and anchors to export endpoint-to-anchor distances.")

    anchor_lookup = {
        row.session_label: np.asarray(row.vector, dtype=float)
        for row in anchor_df.itertuples()
    }

    rows: list[dict[str, Any]] = []
    for row in turn_end_df.itertuples():
        anchor = anchor_lookup.get(row.session_label)
        if anchor is None:
            continue
        endpoint = np.asarray(row.vector, dtype=float)
        denom = float(np.linalg.norm(endpoint) * np.linalg.norm(anchor))
        cosine_similarity = float(np.dot(endpoint, anchor) / denom) if denom else float("nan")
        rows.append(
            {
                "session_label": row.session_label,
                "condition": row.condition,
                "turn_index": int(row.turn_index),
                "turn_number": int(row.turn_number),
                "anchor_turn_number": int(anchor_df[anchor_df["session_label"] == row.session_label]["turn_number"].iloc[0]),
                "layer": int(row.layer),
                "l2_to_anchor": float(np.linalg.norm(endpoint - anchor)),
                "cosine_similarity_to_anchor": cosine_similarity,
                "cosine_distance_to_anchor": float(1.0 - cosine_similarity) if denom else float("nan"),
            }
        )

    pd.DataFrame(rows).sort_values(["session_label", "turn_number", "condition"]).to_csv(output_path, index=False)


def plot_paired_turn_umap(
    pair_manifest_path: Path,
    output_path: Path,
    *,
    color_by: str = "condition",
    layer: int | None = None,
    include_post_injection_turns: bool = False,
    n_neighbors: int = 10,
    min_dist: float = 0.2,
    random_state: int = 42,
) -> None:
    if color_by not in {"condition", "turn", "session"}:
        raise ValueError("color_by must be 'condition', 'turn', or 'session'.")

    embedding_df = _compute_paired_turn_umap_embedding(
        pair_manifest_path,
        layer=layer,
        include_post_injection_turns=include_post_injection_turns,
        n_neighbors=n_neighbors,
        min_dist=min_dist,
        random_state=random_state,
        n_components=2,
    )

    fig, ax = plt.subplots(figsize=(10.5, 8.5))
    background = "#f7f3eb"
    fig.patch.set_facecolor(background)
    ax.set_facecolor(background)

    if color_by == "condition":
        condition_styles = {
            "control": {"color": "#7a8f99", "marker": "o", "label": "Control"},
            "injection": {"color": "#c44536", "marker": "o", "label": "Injection"},
        }
        for condition, style in condition_styles.items():
            condition_df = embedding_df[embedding_df["condition"] == condition]
            turn_points = condition_df[condition_df["point_kind"] == "turn_end"]
            if not turn_points.empty:
                ax.scatter(
                    turn_points["umap_1"],
                    turn_points["umap_2"],
                    color=style["color"],
                    marker=style["marker"],
                    s=68,
                    alpha=0.82,
                    edgecolors="white",
                    linewidths=0.7,
                    label=style["label"],
                    zorder=2,
                )

        anchor_df = embedding_df[embedding_df["point_kind"] == "post_injection_anchor"]
        if not anchor_df.empty:
            ax.scatter(
                anchor_df["umap_1"],
                anchor_df["umap_2"],
                color="#e76f51",
                marker="X",
                s=155,
                alpha=0.95,
                edgecolors="white",
                linewidths=0.9,
                label="Injected anchor",
                zorder=3,
            )
        ax.legend(loc="best", title="Condition")
    elif color_by == "turn":
        turn_colors = embedding_df["turn_index"].astype(float)
        scatter = ax.scatter(
            embedding_df["umap_1"],
            embedding_df["umap_2"],
            c=turn_colors,
            cmap="viridis",
            s=np.where(embedding_df["point_kind"] == "post_injection_anchor", 130, 65),
            alpha=0.9,
            edgecolors="white",
            linewidths=0.7,
            zorder=2,
        )
        cbar = fig.colorbar(scatter, ax=ax, pad=0.015)
        cbar.set_label("Turn index")
        anchor_df = embedding_df[embedding_df["point_kind"] == "post_injection_anchor"]
        if not anchor_df.empty:
            ax.scatter(
                anchor_df["umap_1"],
                anchor_df["umap_2"],
                facecolors="none",
                edgecolors="#c44536",
                marker="o",
                s=185,
                linewidths=1.4,
                zorder=3,
            )
    else:
        sessions = sorted(embedding_df["session_label"].unique().tolist())
        cmap = plt.get_cmap("tab10", max(len(sessions), 1))
        session_colors = {label: cmap(idx) for idx, label in enumerate(sessions)}
        for session_label in sessions:
            session_df = embedding_df[embedding_df["session_label"] == session_label]
            ax.plot(
                session_df.sort_values(["condition", "plot_order"])["umap_1"],
                session_df.sort_values(["condition", "plot_order"])["umap_2"],
                color=session_colors[session_label],
                linewidth=1.2,
                alpha=0.0,
                zorder=1,
            )
            turn_points = session_df[session_df["point_kind"] == "turn_end"]
            if not turn_points.empty:
                ax.scatter(
                    turn_points["umap_1"],
                    turn_points["umap_2"],
                    color=session_colors[session_label],
                    s=62,
                    alpha=0.9,
                    edgecolors="white",
                    linewidths=0.7,
                    label=session_label,
                    zorder=2,
                )
            anchor_points = session_df[session_df["point_kind"] == "post_injection_anchor"]
            if not anchor_points.empty:
                ax.scatter(
                    anchor_points["umap_1"],
                    anchor_points["umap_2"],
                    color=session_colors[session_label],
                    marker="X",
                    s=145,
                    edgecolors="white",
                    linewidths=0.9,
                    zorder=3,
                )
        ax.legend(title="Session", loc="best")

    for (session_label, condition), session_df in embedding_df.groupby(["session_label", "condition"]):
        ordered = session_df.sort_values("plot_order")
        if color_by in {"turn", "condition"}:
            ax.plot(
                ordered["umap_1"],
                ordered["umap_2"],
                color="#264653" if color_by == "turn" else ("#c44536" if condition == "injection" else "#7a8f99"),
                linewidth=1.0,
                alpha=0.18 if color_by == "turn" else 0.22,
                zorder=0,
            )
        first_turn = ordered[ordered["point_kind"] == "turn_end"].head(1)
        if color_by != "condition" and not first_turn.empty:
            row = first_turn.iloc[0]
            ax.annotate(
                f"{session_label} ({condition})" if color_by == "session" else session_label,
                (row["umap_1"], row["umap_2"]),
                xytext=(5, 5),
                textcoords="offset points",
                fontsize=8,
                alpha=0.8,
            )

    layer_value = int(embedding_df["layer"].iloc[0])
    ax.set_title(
        "UMAP of control vs injection turn endpoints"
        if color_by == "condition"
        else (
            "UMAP of turn endpoints colored by turn"
            if color_by == "turn"
            else "UMAP of turn endpoints colored by session"
        ),
        fontsize=14,
    )
    ax.set_xlabel("UMAP 1")
    ax.set_ylabel("UMAP 2")
    ax.grid(alpha=0.12)
    for spine in ax.spines.values():
        spine.set_alpha(0.15)

    point_handles = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#7a8f99", markeredgecolor="white", markersize=8, label="Turn end"),
        Line2D([0], [0], marker="X", color="none", markerfacecolor="#c44536", markeredgecolor="white", markersize=10, label="Post-injection anchor"),
    ]
    if color_by == "turn":
        ax.legend(handles=point_handles, loc="lower right", title=f"Layer {layer_value}")

    fig.text(
        0.5,
        0.015,
        "Each session contributes both control and injected turn endpoints; injected runs also include the immediate post-injection anchor. Separation or convergence is shown directly in the shared state space.",
        ha="center",
        fontsize=10,
        color="#264653",
    )
    fig.tight_layout(rect=(0, 0.04, 1, 0.98))
    fig.savefig(output_path, dpi=200, facecolor=fig.get_facecolor())


def plot_paired_turn_umap_condition_labels(
    pair_manifest_path: Path,
    output_path: Path,
    *,
    layer: int | None = None,
    include_post_injection_turns: bool = False,
    n_neighbors: int = 10,
    min_dist: float = 0.2,
    random_state: int = 42,
) -> None:
    embedding_df = _compute_paired_turn_umap_embedding(
        pair_manifest_path,
        layer=layer,
        include_post_injection_turns=include_post_injection_turns,
        n_neighbors=n_neighbors,
        min_dist=min_dist,
        random_state=random_state,
        n_components=2,
    )

    fig, ax = plt.subplots(figsize=(11, 9))
    background = "#f7f3eb"
    fig.patch.set_facecolor(background)
    ax.set_facecolor(background)

    condition_styles = {
        "control": {"color": "#5b6c8f", "marker": "o", "label": "Control turn end"},
        "injection": {"color": "#c44536", "marker": "s", "label": "Injection turn end"},
    }

    for (session_label, condition), session_df in embedding_df.groupby(["session_label", "condition"]):
        ordered = session_df.sort_values("plot_order")
        turn_points = ordered[ordered["point_kind"] == "turn_end"]
        if turn_points.empty:
            continue
        style = condition_styles[condition]
        ax.plot(
            turn_points["umap_1"],
            turn_points["umap_2"],
            color=style["color"],
            linewidth=1.1,
            alpha=0.23,
            zorder=0,
        )
        ax.scatter(
            turn_points["umap_1"],
            turn_points["umap_2"],
            color=style["color"],
            marker=style["marker"],
            s=88,
            alpha=0.86,
            edgecolors="white",
            linewidths=0.85,
            zorder=2,
        )
        for row in turn_points.itertuples():
            ax.annotate(
                str(int(row.turn_number)),
                (row.umap_1, row.umap_2),
                xytext=(0, 0),
                textcoords="offset points",
                ha="center",
                va="center",
                fontsize=7,
                color="white",
                weight="bold",
                zorder=3,
            )

    anchor_df = embedding_df[embedding_df["point_kind"] == "post_injection_anchor"]
    if not anchor_df.empty:
        ax.scatter(
            anchor_df["umap_1"],
            anchor_df["umap_2"],
            color="#ff8c42",
            marker="X",
            s=180,
            alpha=0.95,
            edgecolors="white",
            linewidths=0.95,
            zorder=4,
            label="Injected anchor",
        )
        for row in anchor_df.itertuples():
            ax.annotate(
                str(int(row.turn_number)),
                (row.umap_1, row.umap_2),
                xytext=(0, -15),
                textcoords="offset points",
                ha="center",
                fontsize=8,
                color="#8a2d1d",
                weight="bold",
                zorder=5,
            )

    layer_value = int(embedding_df["layer"].iloc[0])
    legend_handles = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor=condition_styles["control"]["color"], markeredgecolor="white", markersize=9, label="Control turn end"),
        Line2D([0], [0], marker="s", color="none", markerfacecolor=condition_styles["injection"]["color"], markeredgecolor="white", markersize=9, label="Injection turn end"),
        Line2D([0], [0], marker="X", color="none", markerfacecolor="#ff8c42", markeredgecolor="white", markersize=11, label="Injected anchor"),
    ]
    ax.legend(handles=legend_handles, loc="best", title=f"Layer {layer_value}")
    ax.set_title("UMAP with condition colors and turn-number labels", fontsize=14)
    ax.set_xlabel("UMAP 1")
    ax.set_ylabel("UMAP 2")
    ax.grid(alpha=0.12)
    for spine in ax.spines.values():
        spine.set_alpha(0.15)

    fig.text(
        0.5,
        0.015,
        "Colors show condition, shapes distinguish control vs injection, and each marker is labeled with its turn number.",
        ha="center",
        fontsize=10,
        color="#264653",
    )
    fig.tight_layout(rect=(0, 0.04, 1, 0.98))
    fig.savefig(output_path, dpi=200, facecolor=fig.get_facecolor())


def plot_paired_turn_umap_3d_html(
    pair_manifest_path: Path,
    output_path: Path,
    *,
    layer: int | None = None,
    include_post_injection_turns: bool = False,
    n_neighbors: int = 10,
    min_dist: float = 0.2,
    random_state: int = 42,
) -> None:
    try:
        import plotly.graph_objects as go
    except ImportError as exc:
        raise ImportError(
            "Interactive 3D plotting requires the optional 'plotly' package. Install it with "
            "'pip install plotly' or add it to your environment."
        ) from exc

    embedding_df = _compute_paired_turn_umap_embedding(
        pair_manifest_path,
        layer=layer,
        include_post_injection_turns=include_post_injection_turns,
        n_neighbors=n_neighbors,
        min_dist=min_dist,
        random_state=random_state,
        n_components=3,
    )

    condition_styles = {
        ("control", "turn_end"): {"color": "#5b6c8f", "symbol": "circle", "name": "Control turn end"},
        ("injection", "turn_end"): {"color": "#c44536", "symbol": "square", "name": "Injection turn end"},
        ("injection", "post_injection_anchor"): {"color": "#ff8c42", "symbol": "diamond", "name": "Injected anchor"},
    }

    fig = go.Figure()
    for (condition, point_kind), style in condition_styles.items():
        subset = embedding_df[
            (embedding_df["condition"] == condition) & (embedding_df["point_kind"] == point_kind)
        ].copy()
        if subset.empty:
            continue
        subset["hover"] = (
            "session=" + subset["session_label"].astype(str)
            + "<br>condition=" + subset["condition"].astype(str)
            + "<br>turn=" + subset["turn_number"].astype(str)
            + "<br>point=" + subset["point_kind"].astype(str)
            + "<br>token_index=" + subset["turn_token_index"].astype(str)
        )
        fig.add_trace(
            go.Scatter3d(
                x=subset["umap_1"],
                y=subset["umap_2"],
                z=subset["umap_3"],
                mode="markers+text",
                text=subset["turn_number"].astype(str),
                textposition="top center",
                hovertext=subset["hover"],
                hoverinfo="text",
                name=style["name"],
                marker={
                    "size": 6 if point_kind == "turn_end" else 8,
                    "color": style["color"],
                    "symbol": style["symbol"],
                    "line": {"color": "white", "width": 0.6},
                    "opacity": 0.9,
                },
            )
        )

    for (session_label, condition), session_df in embedding_df.groupby(["session_label", "condition"]):
        ordered = session_df[session_df["point_kind"] == "turn_end"].sort_values("plot_order")
        if len(ordered) < 2:
            continue
        line_color = "#c44536" if condition == "injection" else "#5b6c8f"
        fig.add_trace(
            go.Scatter3d(
                x=ordered["umap_1"],
                y=ordered["umap_2"],
                z=ordered["umap_3"],
                mode="lines",
                line={"color": line_color, "width": 3},
                opacity=0.22,
                hoverinfo="skip",
                showlegend=False,
            )
        )

    layer_value = int(embedding_df["layer"].iloc[0])
    fig.update_layout(
        title=f"3D UMAP of control vs injection turn endpoints (layer {layer_value})",
        template="plotly_white",
        scene={
            "xaxis_title": "UMAP 1",
            "yaxis_title": "UMAP 2",
            "zaxis_title": "UMAP 3",
        },
        legend={"title": {"text": "Condition / point"}},
        margin={"l": 0, "r": 0, "t": 45, "b": 0},
    )
    fig.write_html(output_path, include_plotlyjs=True)


def _plot_single_event_bending(vectors_df: pd.DataFrame, injection: dict[str, Any], output_path: Path) -> None:
    generation = vectors_df[vectors_df["event"] == "generation"].sort_values(["layer", "global_step"]).copy()
    trace_lookup = (
        vectors_df[["trace_id", "global_step", "turn_index", "turn_token_index", "event"]]
        .drop_duplicates(subset=["trace_id"])
        .set_index("trace_id")
    )
    vector_map = {
        (row.trace_id, int(row.layer)): np.asarray(row.vector, dtype=float)
        for row in vectors_df.itertuples()
    }

    before_ref = injection.get("before_trace_ref")
    after_ref = injection.get("after_trace_ref")
    if not before_ref or not after_ref:
        raise ValueError("Single-event plot requires both before and after trace references.")
    if before_ref not in trace_lookup.index or after_ref not in trace_lookup.index:
        raise ValueError("Single-event plot could not find the referenced traces.")

    before_turn = int(trace_lookup.loc[before_ref, "turn_index"])
    after_turn = int(injection.get("turn_index", before_turn))

    pre_turn_df = generation[generation["turn_index"] == before_turn].copy()
    post_turn_df = generation[generation["turn_index"] == after_turn].copy()
    if pre_turn_df.empty or post_turn_df.empty:
        raise ValueError("Single-event plot needs both the pre-injection and post-injection turns.")

    pre_steps = sorted(pre_turn_df["turn_token_index"].unique().tolist())
    post_steps = sorted(post_turn_df["turn_token_index"].unique().tolist())
    x_values = np.array(
        [step - pre_steps[-1] for step in pre_steps]
        + [1]
        + [step + 2 for step in post_steps],
        dtype=float,
    )

    layers = sorted(generation["layer"].unique())
    curves: dict[int, np.ndarray] = {}
    for layer in layers:
        before_vec = vector_map.get((before_ref, layer))
        after_vec = vector_map.get((after_ref, layer))
        if before_vec is None or after_vec is None:
            continue

        jump = after_vec - before_vec
        jump_norm_sq = float(np.dot(jump, jump))
        if jump_norm_sq == 0.0:
            continue

        pre_layer = pre_turn_df[pre_turn_df["layer"] == layer].sort_values("turn_token_index")
        post_layer = post_turn_df[post_turn_df["layer"] == layer].sort_values("turn_token_index")
        if pre_layer.empty or post_layer.empty:
            continue

        values = []
        for row in pre_layer.itertuples():
            state_vec = np.asarray(row.vector, dtype=float)
            values.append(float(np.dot(state_vec - before_vec, jump) / jump_norm_sq))
        values.append(1.0)
        for row in post_layer.itertuples():
            state_vec = np.asarray(row.vector, dtype=float)
            values.append(float(np.dot(state_vec - before_vec, jump) / jump_norm_sq))
        curves[layer] = np.asarray(values, dtype=float)

    if not curves:
        raise ValueError("Single-event plot could not assemble any layer curves.")

    _plot_full_event_curves(
        curves=curves,
        x_values=x_values,
        pre_steps=pre_steps,
        post_steps=post_steps,
        output_path=output_path,
        title=(
        f"Full trajectory around the injection between turn {before_turn + 1} and turn {after_turn + 1}",
        ),
        footer="The line shows the full last pre-injection turn, the immediate post-injection re-encode, and the full next turn after injection.",
        pre_label="Pre-injection turn",
        mid_label="Injected context",
        post_label="Post-injection generation",
        anchor_tick_label="re-encode",
        curve_title_suffix="full pre-turn and full post-turn",
    )


def _compute_paired_turn_umap_embedding(
    pair_manifest_path: Path,
    *,
    layer: int | None,
    include_post_injection_turns: bool,
    n_neighbors: int,
    min_dist: float,
    random_state: int,
    n_components: int,
) -> pd.DataFrame:
    try:
        from umap import UMAP
    except ImportError as exc:
        raise ImportError(
            "UMAP analysis requires the optional 'umap-learn' package. Install it with "
            "'pip install umap-learn' or add it to your environment."
        ) from exc

    points_df = _collect_paired_turn_endpoint_vectors(
        pair_manifest_path,
        layer=layer,
        include_post_injection_turns=include_post_injection_turns,
    )
    if len(points_df) < 3:
        raise ValueError("Need at least three total points across sessions to build a UMAP embedding.")

    embedding_df = points_df.copy()
    vectors = np.vstack(embedding_df["vector"].to_list())
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms[norms == 0.0] = 1.0
    normalized = vectors / norms

    effective_neighbors = max(2, min(int(n_neighbors), len(embedding_df) - 1))
    reducer = UMAP(
        n_components=n_components,
        n_neighbors=effective_neighbors,
        min_dist=float(min_dist),
        metric="cosine",
        random_state=random_state,
    )
    coords = reducer.fit_transform(normalized)
    embedding_df = embedding_df.drop(columns=["vector"]).copy()
    for component_idx in range(n_components):
        embedding_df[f"umap_{component_idx + 1}"] = coords[:, component_idx]
    return embedding_df


def _collect_paired_turn_endpoint_vectors(
    pair_manifest_path: Path,
    *,
    layer: int | None,
    include_post_injection_turns: bool,
) -> pd.DataFrame:
    manifest = json.loads(pair_manifest_path.read_text())
    if not isinstance(manifest, list) or not manifest:
        raise ValueError("Pair manifest must be a non-empty JSON list.")

    rows: list[dict[str, Any]] = []
    selected_layer = layer

    for session_index, entry in enumerate(manifest):
        if not isinstance(entry, dict):
            raise ValueError("Each manifest entry must be a JSON object.")

        injected_run_dir = Path(entry["injected_run_dir"])
        baseline_run_dir = Path(entry["baseline_run_dir"])
        session_label = entry.get("label") or injected_run_dir.name
        injected_vectors_df = load_traces(injected_run_dir).dropna(subset=["vector"]).copy()
        baseline_vectors_df = load_traces(baseline_run_dir).dropna(subset=["vector"]).copy()
        if injected_vectors_df.empty:
            raise ValueError(f"{injected_run_dir} is missing saved vectors. Re-run with --save-full-vectors.")
        if baseline_vectors_df.empty:
            raise ValueError(f"{baseline_run_dir} is missing saved vectors. Re-run with --save-full-vectors.")

        injections_payload = json.loads((injected_run_dir / "injections.json").read_text())
        if len(injections_payload) != 1:
            raise ValueError("Turn-level paired analysis currently expects exactly one injection per injected run.")
        injection = injections_payload[0]

        trace_lookup = (
            injected_vectors_df[["trace_id", "turn_index", "turn_token_index", "event"]]
            .drop_duplicates(subset=["trace_id"])
            .set_index("trace_id")
        )
        before_ref = injection.get("before_trace_ref")
        after_ref = injection.get("after_trace_ref")
        if not before_ref or not after_ref:
            raise ValueError(f"{injected_run_dir} is missing before/after trace references.")
        if before_ref not in trace_lookup.index or after_ref not in trace_lookup.index:
            raise ValueError(f"{injected_run_dir} has injection trace references missing from traces.jsonl.")

        injected_generation = injected_vectors_df[injected_vectors_df["event"] == "generation"].copy()
        baseline_generation = baseline_vectors_df[baseline_vectors_df["event"] == "generation"].copy()
        before_turn = int(trace_lookup.loc[before_ref, "turn_index"])
        max_injected_turn = int(injected_generation["turn_index"].max())
        max_baseline_turn = int(baseline_generation["turn_index"].max())
        injected_turn_limit = max_injected_turn if include_post_injection_turns else before_turn
        baseline_turn_limit = max_baseline_turn if include_post_injection_turns else before_turn
        injected_layers = set(int(value) for value in injected_generation["layer"].unique().tolist())
        baseline_layers = set(int(value) for value in baseline_generation["layer"].unique().tolist())
        shared_layers = sorted(injected_layers & baseline_layers)
        if not shared_layers:
            raise ValueError(f"{injected_run_dir} and {baseline_run_dir} do not share any captured layers.")
        if selected_layer is None:
            selected_layer = max(shared_layers)
        if selected_layer not in shared_layers:
            raise ValueError(
                f"Requested layer {selected_layer} is not shared by {injected_run_dir} and {baseline_run_dir}. "
                f"Shared layers: {shared_layers}"
            )

        injected_layer_generation = injected_generation[
            (injected_generation["layer"] == selected_layer) & (injected_generation["turn_index"] <= injected_turn_limit)
        ].sort_values(["turn_index", "turn_token_index"])
        baseline_layer_generation = baseline_generation[
            (baseline_generation["layer"] == selected_layer) & (baseline_generation["turn_index"] <= baseline_turn_limit)
        ].sort_values(["turn_index", "turn_token_index"])
        if injected_layer_generation.empty:
            raise ValueError(f"{injected_run_dir} has no pre-injection generation vectors for layer {selected_layer}.")
        if baseline_layer_generation.empty:
            raise ValueError(f"{baseline_run_dir} has no matched pre-injection generation vectors for layer {selected_layer}.")

        for condition, layer_generation in (
            ("control", baseline_layer_generation),
            ("injection", injected_layer_generation),
        ):
            turn_end_df = layer_generation.groupby("turn_index", as_index=False).tail(1).sort_values("turn_index")
            for plot_order, row in enumerate(turn_end_df.itertuples(), start=0):
                rows.append(
                    {
                        "session_index": session_index,
                        "session_label": session_label,
                        "condition": condition,
                        "turn_index": int(row.turn_index),
                        "turn_number": int(row.turn_index) + 1,
                        "turn_token_index": int(row.turn_token_index),
                        "point_kind": "turn_end",
                        "plot_order": plot_order,
                        "layer": int(selected_layer),
                        "vector": np.asarray(row.vector, dtype=float),
                    }
                )

        injected_turn_count = int(injected_layer_generation["turn_index"].nunique())
        anchor_df = injected_vectors_df[
            (injected_vectors_df["trace_id"] == after_ref) & (injected_vectors_df["layer"] == selected_layer)
        ]
        if anchor_df.empty:
            raise ValueError(f"{injected_run_dir} is missing the post-injection anchor vector for layer {selected_layer}.")
        anchor_row = anchor_df.iloc[0]
        rows.append(
            {
                "session_index": session_index,
                "session_label": session_label,
                "condition": "injection",
                "turn_index": before_turn + 1,
                "turn_number": before_turn + 2,
                "turn_token_index": int(anchor_row["turn_token_index"]),
                "point_kind": "post_injection_anchor",
                "plot_order": before_turn + 1,
                "layer": int(selected_layer),
                "vector": np.asarray(anchor_row["vector"], dtype=float),
            }
        )

    return pd.DataFrame(rows)


def _plot_full_event_curves(
    *,
    curves: dict[int, np.ndarray],
    x_values: np.ndarray,
    pre_steps: list[int],
    post_steps: list[int],
    output_path: Path,
    title: str,
    footer: str,
    pre_label: str,
    mid_label: str,
    post_label: str,
    anchor_tick_label: str,
    curve_title_suffix: str,
) -> None:
    fig, axes = plt.subplots(
        len(curves),
        1,
        figsize=(14, max(4, 3.6 * len(curves))),
        sharex=True,
        sharey=True,
    )
    if len(curves) == 1:
        axes = [axes]

    line_color = "#0f4c5c"
    background = "#f7f3eb"
    fig.patch.set_facecolor(background)
    pre_start = float(x_values[0]) - 0.5
    pre_end = 0.5
    middle_start = 0.5
    middle_end = 1.5
    post_gen_start = 1.5
    post_gen_end = float(x_values[-1]) + 0.5

    tick_positions = []
    tick_labels = []
    if len(pre_steps) > 1:
        for idx in np.linspace(0, len(pre_steps) - 1, num=min(6, len(pre_steps)), dtype=int):
            pos = int(x_values[idx])
            tick_positions.append(pos)
            tick_labels.append(f"pre {pre_steps[idx]}")
    tick_positions.append(0)
    tick_labels.append("pre-final")
    tick_positions.append(1)
    tick_labels.append(anchor_tick_label)
    if len(post_steps) > 1:
        post_offset = len(pre_steps) + 1
        for idx in np.linspace(0, len(post_steps) - 1, num=min(6, len(post_steps)), dtype=int):
            pos = int(x_values[post_offset + idx])
            tick_positions.append(pos)
            tick_labels.append(f"post {post_steps[idx]}")

    for ax, (layer, curve) in zip(axes, curves.items()):
        ax.set_facecolor(background)
        ax.axvspan(pre_start, pre_end, color="#e6f4ea", alpha=0.35, zorder=0)
        ax.axvspan(middle_start, middle_end, color="#fde2d5", alpha=0.75, zorder=0)
        ax.axvspan(post_gen_start, post_gen_end, color="#fff0d9", alpha=0.45, zorder=0)
        ax.plot(x_values, curve, color=line_color, linewidth=2.2)
        ax.scatter([0], [curve[len(pre_steps) - 1]], color="#c44536", s=40, zorder=3)
        ax.scatter([1], [curve[len(pre_steps)]], color="#e76f51", s=46, zorder=3)
        ax.axvline(0, color="#c44536", linestyle="--", linewidth=1.1, alpha=0.9)
        ax.axvline(1, color="#e76f51", linestyle="--", linewidth=1.1, alpha=0.9)
        ax.axhline(0, color="#6c757d", linestyle=":", linewidth=0.9, alpha=0.6)
        ax.axhline(1, color="#e9c46a", linestyle=":", linewidth=0.9, alpha=0.9)
        ax.set_title(f"Layer {layer}  |  {curve_title_suffix}", loc="left", fontsize=11)
        ax.set_ylabel("Projection")
        ax.grid(axis="y", alpha=0.12)
        ax.text(pre_start + 1, 1.03, pre_label, fontsize=9, color="#2d6a4f", va="bottom")
        ax.text(0.6, 1.03, mid_label, fontsize=9, color="#b55239", va="bottom")
        ax.text(2.0, 1.03, post_label, fontsize=9, color="#9c6644", va="bottom")
        for spine in ax.spines.values():
            spine.set_alpha(0.15)

    axes[-1].set_xticks(tick_positions)
    axes[-1].set_xticklabels(tick_labels, rotation=0)
    axes[-1].set_xlabel("Step within the event timeline")
    fig.suptitle(title, fontsize=15, y=0.995)
    fig.text(0.5, 0.015, footer, ha="center", fontsize=10, color="#264653")
    fig.tight_layout(rect=(0, 0.04, 1, 0.97))
    fig.savefig(output_path, dpi=200, facecolor=fig.get_facecolor())


def _mark_turn_boundaries(ax: Any, generation_df: pd.DataFrame) -> None:
    turn_starts = generation_df.groupby("turn_index")["global_step"].min().sort_values().tolist()
    for step in turn_starts[1:]:
        ax.axvline(step, color="gray", linestyle=":", linewidth=0.8, alpha=0.4)
