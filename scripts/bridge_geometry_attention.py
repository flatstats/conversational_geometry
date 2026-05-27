from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from conversational_geometry.analysis import load_traces


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Bridge paired attention deltas with turn-level hidden-state geometry."
    )
    parser.add_argument(
        "--paired-diff-csv",
        action="append",
        required=True,
        help="Path to a *_paired_diff.csv file. Repeat for multiple probe outputs.",
    )
    parser.add_argument("--output-dir", help="Optional directory to write CSV summaries into")
    parser.add_argument("--top-n", type=int, default=20, help="How many rows to show in the printed summaries")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    attention_df = _load_attention_rows(args.paired_diff_csv)
    if attention_df.empty:
        raise SystemExit("No paired attention rows were loaded.")

    geometry_df = _compute_geometry_rows(attention_df)
    bridged_df = attention_df.merge(
        geometry_df,
        on=["pair_label", "turn_index", "layer", "source_csv"],
        how="left",
    )

    head_summary = _summarize_heads(bridged_df)
    turn_summary = _summarize_turns(bridged_df)
    case_summary = _summarize_cases(bridged_df)

    print("Bridged Head Summary")
    print(head_summary.head(args.top_n).to_string(index=False))
    print("\nBridged Turn Summary")
    print(turn_summary.head(args.top_n).to_string(index=False))
    print("\nBridged Case Summary")
    print(case_summary.head(args.top_n).to_string(index=False))

    if args.output_dir:
        output_dir = Path(args.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        bridged_path = output_dir / "bridged_detail.csv"
        head_path = output_dir / "bridged_head_summary.csv"
        turn_path = output_dir / "bridged_turn_summary.csv"
        case_path = output_dir / "bridged_case_summary.csv"
        bridged_df.to_csv(bridged_path, index=False)
        head_summary.to_csv(head_path, index=False)
        turn_summary.to_csv(turn_path, index=False)
        case_summary.to_csv(case_path, index=False)
        print(f"\nWrote {bridged_path}")
        print(f"Wrote {head_path}")
        print(f"Wrote {turn_path}")
        print(f"Wrote {case_path}")


def _load_attention_rows(paths: list[str]) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for raw_path in paths:
        path = Path(raw_path)
        df = pd.read_csv(path)
        df["source_csv"] = str(path)
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def _compute_geometry_rows(attention_df: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    cache: dict[tuple[str, str], tuple[pd.DataFrame, pd.DataFrame]] = {}

    grouped = attention_df.groupby(["pair_label", "source_csv", "run_dir_injection", "run_dir_control", "turn_index", "layer"])
    for (pair_label, source_csv, run_dir_injection, run_dir_control, turn_index, layer), _ in grouped:
        cache_key = (run_dir_injection, run_dir_control)
        if cache_key not in cache:
            injected_df = load_traces(Path(run_dir_injection)).dropna(subset=["vector"]).copy()
            control_df = load_traces(Path(run_dir_control)).dropna(subset=["vector"]).copy()
            if injected_df.empty or control_df.empty:
                raise ValueError(
                    f"Missing full vectors for {run_dir_injection} or {run_dir_control}. Re-run with --save-full-vectors."
                )
            cache[cache_key] = (injected_df, control_df)

        injected_df, control_df = cache[cache_key]
        injected_turn = _select_turn_start_vector(injected_df, turn_index=int(turn_index), layer=int(layer))
        control_turn = _select_turn_start_vector(control_df, turn_index=int(turn_index), layer=int(layer))
        if injected_turn is None or control_turn is None:
            continue

        injected_vec = np.asarray(injected_turn["vector"], dtype=float)
        control_vec = np.asarray(control_turn["vector"], dtype=float)
        delta = injected_vec - control_vec
        l2_distance = float(np.linalg.norm(delta))
        denom = float(np.linalg.norm(injected_vec) * np.linalg.norm(control_vec))
        cosine_similarity = float(np.dot(injected_vec, control_vec) / denom) if denom else float("nan")
        cosine_distance = float(1.0 - cosine_similarity) if denom else float("nan")

        rows.append(
            {
                "pair_label": pair_label,
                "source_csv": source_csv,
                "turn_index": int(turn_index),
                "layer": int(layer),
                "geometry_l2_distance": l2_distance,
                "geometry_cosine_distance": cosine_distance,
                "geometry_injected_norm": float(np.linalg.norm(injected_vec)),
                "geometry_control_norm": float(np.linalg.norm(control_vec)),
            }
        )
    return pd.DataFrame(rows)


def _select_turn_start_vector(df: pd.DataFrame, *, turn_index: int, layer: int) -> pd.Series | None:
    subset = df[
        (df["event"] == "generation")
        & (df["turn_index"] == turn_index)
        & (df["turn_token_index"] == 0)
        & (df["layer"] == layer)
    ].copy()
    if subset.empty:
        return None
    subset = subset.sort_values(["global_step"]).reset_index(drop=True)
    return subset.iloc[0]


def _summarize_heads(df: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for (layer, head), group in df.groupby(["layer", "head"], sort=False):
        rows.append(
            {
                "layer": int(layer),
                "head": int(head),
                "cases_present": int(group["pair_label"].nunique()),
                "turns_present": int(group["turn_index"].nunique()),
                "mean_punctuation_delta": float(group["punctuation_attention_mass_delta"].mean()),
                "mean_abs_punctuation_delta": float(group["punctuation_attention_mass_delta"].abs().mean()),
                "mean_recent_delta": float(group["recent_attention_mass_delta"].mean()),
                "mean_entropy_delta": float(group["attention_entropy_delta"].mean()),
                **_optional_delta_summary(group, "boundary_attention_mass_delta", "boundary"),
                "mean_geometry_l2_distance": float(group["geometry_l2_distance"].mean()),
                "mean_geometry_cosine_distance": float(group["geometry_cosine_distance"].mean()),
            }
        )
    return pd.DataFrame(rows).sort_values(
        ["cases_present", "mean_abs_punctuation_delta", "mean_geometry_l2_distance"],
        ascending=[False, False, False],
        kind="stable",
    )


def _summarize_turns(df: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for (turn_index, source_csv), group in df.groupby(["turn_index", "source_csv"], sort=False):
        rows.append(
            {
                "turn_index": int(turn_index),
                "turn_number": int(turn_index) + 1,
                "source_csv": source_csv,
                "pair_label": group["pair_label"].iloc[0],
                "heads_positive": int((group["punctuation_attention_mass_delta"] > 0).sum()),
                "heads_negative": int((group["punctuation_attention_mass_delta"] < 0).sum()),
                "mean_punctuation_delta": float(group["punctuation_attention_mass_delta"].mean()),
                "mean_abs_punctuation_delta": float(group["punctuation_attention_mass_delta"].abs().mean()),
                "max_abs_punctuation_delta": float(group["punctuation_attention_mass_delta"].abs().max()),
                **_optional_delta_summary(group, "boundary_attention_mass_delta", "boundary"),
                "mean_geometry_l2_distance": float(group["geometry_l2_distance"].mean()),
                "max_geometry_l2_distance": float(group["geometry_l2_distance"].max()),
                "mean_geometry_cosine_distance": float(group["geometry_cosine_distance"].mean()),
            }
        )
    return pd.DataFrame(rows).sort_values(
        ["pair_label", "turn_index"],
        ascending=[True, True],
        kind="stable",
    )


def _summarize_cases(df: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for pair_label, group in df.groupby("pair_label", sort=False):
        rows.append(
            {
                "pair_label": pair_label,
                "turns_present": int(group["turn_index"].nunique()),
                "mean_abs_punctuation_delta": float(group["punctuation_attention_mass_delta"].abs().mean()),
                "max_abs_punctuation_delta": float(group["punctuation_attention_mass_delta"].abs().max()),
                **_optional_delta_summary(group, "boundary_attention_mass_delta", "boundary"),
                "mean_geometry_l2_distance": float(group["geometry_l2_distance"].mean()),
                "max_geometry_l2_distance": float(group["geometry_l2_distance"].max()),
                "mean_geometry_cosine_distance": float(group["geometry_cosine_distance"].mean()),
            }
        )
    return pd.DataFrame(rows).sort_values(
        ["mean_geometry_l2_distance", "mean_abs_punctuation_delta"],
        ascending=[False, False],
        kind="stable",
    )


def _optional_delta_summary(group: pd.DataFrame, column: str, label: str) -> dict[str, float]:
    if column not in group.columns:
        return {}
    values = group[column]
    return {
        f"mean_{label}_delta": float(values.mean()),
        f"mean_abs_{label}_delta": float(values.abs().mean()),
        f"max_abs_{label}_delta": float(values.abs().max()),
    }


if __name__ == "__main__":
    main()
