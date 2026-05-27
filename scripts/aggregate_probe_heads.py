from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


METRIC_CHOICES = {
    "punctuation": "punctuation_attention_mass_delta",
    "recent": "recent_attention_mass_delta",
    "entropy": "attention_entropy_delta",
    "boundary": "boundary_attention_mass_delta",
    "max": "max_attention_delta",
    "argmax": "argmax_distance_from_end_delta",
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Aggregate recurring attention-head shifts across paired probe CSVs.")
    parser.add_argument(
        "--paired-diff-csv",
        action="append",
        required=True,
        help="Path to a *_paired_diff.csv file. Repeat for multiple probe outputs.",
    )
    parser.add_argument(
        "--metric",
        choices=sorted(METRIC_CHOICES),
        default="punctuation",
        help="Primary metric used for recurrence ranking",
    )
    parser.add_argument("--pair-label", action="append", help="Restrict to one or more pair labels")
    parser.add_argument("--turn-index", type=int, action="append", help="Restrict to one or more 0-based turn indices")
    parser.add_argument("--probe-kind", choices=["reencode", "generation"], help="Restrict to one probe kind")
    parser.add_argument("--probe-step", type=int, action="append", help="Restrict to one or more probe steps")
    parser.add_argument("--top-n", type=int, default=20, help="How many rows to show in the printed report")
    parser.add_argument("--output-dir", help="Optional directory to write CSV summaries into")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    metric_column = METRIC_CHOICES[args.metric]
    df = _load_inputs(args.paired_diff_csv)
    df = _apply_filters(
        df,
        pair_labels=set(args.pair_label or []),
        turn_indices=set(args.turn_index or []),
        probe_kind=args.probe_kind,
        probe_steps=set(args.probe_step or []),
    )
    if df.empty:
        raise SystemExit("No rows matched the requested filters.")

    head_summary = _summarize_heads(df, metric_column=metric_column)
    turn_summary = _summarize_turns(df, metric_column=metric_column)
    case_summary = _summarize_cases(df, metric_column=metric_column)

    print("Recurring Heads")
    print(head_summary.head(args.top_n).to_string(index=False))
    print("\nTurn Summary")
    print(turn_summary.head(args.top_n).to_string(index=False))
    print("\nCase Summary")
    print(case_summary.head(args.top_n).to_string(index=False))

    if args.output_dir:
        output_dir = Path(args.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        head_path = output_dir / "head_summary.csv"
        turn_path = output_dir / "turn_summary.csv"
        case_path = output_dir / "case_summary.csv"
        detail_path = output_dir / "combined_detail.csv"
        head_summary.to_csv(head_path, index=False)
        turn_summary.to_csv(turn_path, index=False)
        case_summary.to_csv(case_path, index=False)
        df.to_csv(detail_path, index=False)
        print(f"\nWrote {head_path}")
        print(f"Wrote {turn_path}")
        print(f"Wrote {case_path}")
        print(f"Wrote {detail_path}")


def _load_inputs(paths: list[str]) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for raw_path in paths:
        path = Path(raw_path)
        df = pd.read_csv(path)
        df["source_csv"] = str(path)
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def _apply_filters(
    df: pd.DataFrame,
    *,
    pair_labels: set[str],
    turn_indices: set[int],
    probe_kind: str | None,
    probe_steps: set[int],
) -> pd.DataFrame:
    filtered = df.copy()
    if pair_labels:
        filtered = filtered[filtered["pair_label"].isin(pair_labels)]
    if turn_indices:
        filtered = filtered[filtered["turn_index"].isin(turn_indices)]
    if probe_kind is not None:
        filtered = filtered[filtered["probe_kind"] == probe_kind]
    if probe_steps:
        filtered = filtered[filtered["probe_step"].isin(probe_steps)]
    return filtered


def _summarize_heads(df: pd.DataFrame, *, metric_column: str) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for (layer, head), group in df.groupby(["layer", "head"], sort=False):
        rows.append(
            {
                "layer": int(layer),
                "head": int(head),
                "cases_present": int(group["pair_label"].nunique()),
                "turns_present": int(group["turn_index"].nunique()),
                "sources_present": int(group["source_csv"].nunique()),
                "positive_metric_count": int((group[metric_column] > 0).sum()),
                "negative_metric_count": int((group[metric_column] < 0).sum()),
                "mean_metric": float(group[metric_column].mean()),
                "mean_abs_metric": float(group[metric_column].abs().mean()),
                "max_abs_metric": float(group[metric_column].abs().max()),
                "mean_recent_delta": float(group["recent_attention_mass_delta"].mean()),
                "mean_entropy_delta": float(group["attention_entropy_delta"].mean()),
                **_optional_delta_summary(group, "boundary_attention_mass_delta", "boundary"),
            }
        )
    return pd.DataFrame(rows).sort_values(
        ["cases_present", "mean_abs_metric"],
        ascending=[False, False],
        kind="stable",
    )


def _summarize_turns(df: pd.DataFrame, *, metric_column: str) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for (turn_index, probe_kind, probe_step), group in df.groupby(
        ["turn_index", "probe_kind", "probe_step"],
        sort=False,
    ):
        rows.append(
            {
                "turn_index": int(turn_index),
                "turn_number": int(turn_index) + 1,
                "probe_kind": probe_kind,
                "probe_step": int(probe_step),
                "cases_present": int(group["pair_label"].nunique()),
                "heads_positive": int((group[metric_column] > 0).sum()),
                "heads_negative": int((group[metric_column] < 0).sum()),
                "mean_metric": float(group[metric_column].mean()),
                "mean_abs_metric": float(group[metric_column].abs().mean()),
                "max_abs_metric": float(group[metric_column].abs().max()),
                **_optional_delta_summary(group, "boundary_attention_mass_delta", "boundary"),
            }
        )
    return pd.DataFrame(rows).sort_values(
        ["cases_present", "mean_abs_metric"],
        ascending=[False, False],
        kind="stable",
    )


def _summarize_cases(df: pd.DataFrame, *, metric_column: str) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for pair_label, group in df.groupby("pair_label", sort=False):
        rows.append(
            {
                "pair_label": pair_label,
                "turns_present": int(group["turn_index"].nunique()),
                "sources_present": int(group["source_csv"].nunique()),
                "heads_positive": int((group[metric_column] > 0).sum()),
                "heads_negative": int((group[metric_column] < 0).sum()),
                "mean_metric": float(group[metric_column].mean()),
                "mean_abs_metric": float(group[metric_column].abs().mean()),
                "max_abs_metric": float(group[metric_column].abs().max()),
                **_optional_delta_summary(group, "boundary_attention_mass_delta", "boundary"),
            }
        )
    return pd.DataFrame(rows).sort_values(
        ["mean_abs_metric", "max_abs_metric"],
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
