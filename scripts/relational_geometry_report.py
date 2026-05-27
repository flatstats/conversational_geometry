from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Aggregate relational geometry benchmark run directories.")
    parser.add_argument(
        "--root",
        action="append",
        required=True,
        help="Benchmark output root containing per-case summary.json files. Repeat for base/instruct.",
    )
    parser.add_argument("--output-dir", required=True, help="Directory for aggregate CSV summaries.")
    parser.add_argument("--top-n", type=int, default=20)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    runs = discover_runs([Path(root) for root in args.root])
    if not runs:
        raise SystemExit("No summary.json files found under the requested roots.")

    detail_df = load_detail(runs)
    cosine_df = load_cosines(runs)
    fold_df = load_folds(runs)
    case_summary = summarize_cases(detail_df, cosine_df, fold_df)
    turn_summary = summarize_turns(detail_df, cosine_df, fold_df)
    layer_summary = summarize_layers(detail_df, cosine_df)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    detail_df.to_csv(output_dir / "aggregate_layer_turn_detail.csv", index=False)
    cosine_df.to_csv(output_dir / "aggregate_pair_cosine.csv", index=False)
    fold_df.to_csv(output_dir / "aggregate_fold_flattening.csv", index=False)
    case_summary.to_csv(output_dir / "aggregate_case_summary.csv", index=False)
    turn_summary.to_csv(output_dir / "aggregate_turn_summary.csv", index=False)
    layer_summary.to_csv(output_dir / "aggregate_layer_summary.csv", index=False)

    print("Aggregate Case Summary")
    print(case_summary.head(args.top_n).to_string(index=False))
    print("\nAggregate Turn Summary")
    print(turn_summary.head(args.top_n).to_string(index=False))
    print("\nAggregate Layer Summary")
    print(layer_summary.head(args.top_n).to_string(index=False))
    print(f"\nWrote aggregate CSVs to {output_dir}")


def discover_runs(roots: list[Path]) -> list[dict[str, Any]]:
    runs: list[dict[str, Any]] = []
    for root in roots:
        for summary_path in sorted(root.rglob("summary.json")):
            summary = json.loads(summary_path.read_text())
            outputs = summary.get("outputs", {})
            if "layer_turn_metrics" not in outputs or "pair_cosine" not in outputs:
                continue
            runs.append(
                {
                    "root": str(root),
                    "run_dir": str(summary_path.parent),
                    "summary_path": str(summary_path),
                    "model_name": summary.get("model_name", ""),
                    "case_id": summary.get("case_id", summary_path.parent.name),
                    "case_type": summary.get("case_type", "unknown"),
                    "prompt_format": summary.get("prompt_format", ""),
                    "metrics_path": outputs["layer_turn_metrics"],
                    "cosine_path": outputs["pair_cosine"],
                    "fold_path": outputs.get("fold_flattening"),
                }
            )
    return runs


def load_detail(runs: list[dict[str, Any]]) -> pd.DataFrame:
    frames = []
    for run in runs:
        df = pd.read_csv(run["metrics_path"])
        df = annotate(df, run)
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def load_cosines(runs: list[dict[str, Any]]) -> pd.DataFrame:
    frames = []
    for run in runs:
        df = pd.read_csv(run["cosine_path"])
        df = annotate(df, run)
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def load_folds(runs: list[dict[str, Any]]) -> pd.DataFrame:
    frames = []
    for run in runs:
        fold_path = run.get("fold_path")
        if not fold_path or not Path(fold_path).exists():
            continue
        df = pd.read_csv(fold_path)
        df = annotate(df, run)
        frames.append(df)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def annotate(df: pd.DataFrame, run: dict[str, Any]) -> pd.DataFrame:
    df = df.copy()
    for key in ["root", "run_dir", "model_name", "case_id", "case_type", "prompt_format"]:
        df[key] = run[key]
    return df


def summarize_cases(detail_df: pd.DataFrame, cosine_df: pd.DataFrame, fold_df: pd.DataFrame) -> pd.DataFrame:
    delta_df = post_norm_delta(detail_df)
    cosine_post = cosine_df[cosine_df["stage"] == "post_norm"].copy()
    rows = []
    for keys, group in delta_df.groupby(["model_name", "case_type", "case_id"], sort=False):
        model_name, case_type, case_id = keys
        cos_group = cosine_post[
            (cosine_post["model_name"] == model_name)
            & (cosine_post["case_type"] == case_type)
            & (cosine_post["case_id"] == case_id)
        ]
        fold_group = fold_df[
            (fold_df["model_name"] == model_name)
            & (fold_df["case_type"] == case_type)
            & (fold_df["case_id"] == case_id)
        ] if not fold_df.empty else pd.DataFrame()
        rows.append(
            {
                "model_name": model_name,
                "case_type": case_type,
                "case_id": case_id,
                "mean_post_norm_eff_dim_delta": float(group["effective_dimensionality_delta"].mean()),
                "mean_post_norm_eff_dim_norm_delta": float(group["effective_dimensionality_normalized_delta"].mean()),
                "layers_rel_gt_count": int((group["effective_dimensionality_delta"] > 0).sum()),
                "rows": int(len(group)),
                "mean_post_norm_cosine_distance": float(cos_group["cosine_distance"].mean()),
                "max_post_norm_cosine_distance": float(cos_group["cosine_distance"].max()),
                **fold_summary_fields(fold_group),
            }
        )
    return pd.DataFrame(rows).sort_values(
        ["model_name", "case_type", "mean_post_norm_cosine_distance"],
        ascending=[True, True, False],
        kind="stable",
    )


def summarize_turns(detail_df: pd.DataFrame, cosine_df: pd.DataFrame, fold_df: pd.DataFrame) -> pd.DataFrame:
    delta_df = post_norm_delta(detail_df)
    cosine_post = cosine_df[cosine_df["stage"] == "post_norm"].copy()
    rows = []
    for keys, group in delta_df.groupby(["model_name", "case_type", "turn_number"], sort=False):
        model_name, case_type, turn_number = keys
        cos_group = cosine_post[
            (cosine_post["model_name"] == model_name)
            & (cosine_post["case_type"] == case_type)
            & (cosine_post["turn_number"] == turn_number)
        ]
        rows.append(
            {
                "model_name": model_name,
                "case_type": case_type,
                "turn_number": int(turn_number),
                "cases": int(group["case_id"].nunique()),
                "mean_post_norm_eff_dim_delta": float(group["effective_dimensionality_delta"].mean()),
                "mean_post_norm_eff_dim_norm_delta": float(group["effective_dimensionality_normalized_delta"].mean()),
                "mean_post_norm_cosine_distance": float(cos_group["cosine_distance"].mean()),
                "min_post_norm_cosine_similarity": float(cos_group["cosine_similarity"].min()),
            }
        )
    return pd.DataFrame(rows).sort_values(["model_name", "case_type", "turn_number"], kind="stable")


def summarize_layers(detail_df: pd.DataFrame, cosine_df: pd.DataFrame) -> pd.DataFrame:
    delta_df = post_norm_delta(detail_df)
    cosine_post = cosine_df[cosine_df["stage"] == "post_norm"].copy()
    rows = []
    for keys, group in delta_df.groupby(["model_name", "case_type", "layer"], sort=False):
        model_name, case_type, layer = keys
        cos_group = cosine_post[
            (cosine_post["model_name"] == model_name)
            & (cosine_post["case_type"] == case_type)
            & (cosine_post["layer"] == layer)
        ]
        rows.append(
            {
                "model_name": model_name,
                "case_type": case_type,
                "layer": int(layer),
                "cases": int(group["case_id"].nunique()),
                "mean_post_norm_eff_dim_delta": float(group["effective_dimensionality_delta"].mean()),
                "mean_post_norm_eff_dim_norm_delta": float(group["effective_dimensionality_normalized_delta"].mean()),
                "mean_post_norm_cosine_distance": float(cos_group["cosine_distance"].mean()),
                "min_post_norm_cosine_similarity": float(cos_group["cosine_similarity"].min()),
            }
        )
    return pd.DataFrame(rows).sort_values(
        ["model_name", "case_type", "mean_post_norm_cosine_distance"],
        ascending=[True, True, False],
        kind="stable",
    )


def post_norm_delta(detail_df: pd.DataFrame) -> pd.DataFrame:
    post = detail_df[detail_df["stage"] == "post_norm"].copy()
    index_cols = ["root", "run_dir", "model_name", "case_type", "case_id", "turn_number", "layer"]
    value_cols = ["effective_dimensionality", "effective_dimensionality_normalized", "total_variance"]
    pivot = post.pivot_table(index=index_cols, columns="condition", values=value_cols, aggfunc="mean")
    pivot.columns = [f"{metric}_{condition}" for metric, condition in pivot.columns]
    pivot = pivot.reset_index()
    for metric in value_cols:
        left = f"{metric}_relational"
        right = f"{metric}_transactional"
        if left in pivot and right in pivot:
            pivot[f"{metric}_delta"] = pivot[left] - pivot[right]
    return pivot


def fold_summary_fields(fold_group: pd.DataFrame) -> dict[str, float]:
    if fold_group.empty:
        return {}
    pivot = fold_group.pivot_table(
        index=["turn_number", "layer"],
        columns="condition",
        values="effective_dimensionality_survival_ratio",
        aggfunc="mean",
    ).reset_index()
    if "relational" not in pivot or "transactional" not in pivot:
        return {}
    delta = pivot["relational"] - pivot["transactional"]
    return {
        "mean_survival_ratio_delta": float(delta.mean()),
        "median_survival_ratio_delta": float(delta.median()),
        "survival_ratio_delta_positive_rows": int((delta > 0).sum()),
    }


if __name__ == "__main__":
    main()
