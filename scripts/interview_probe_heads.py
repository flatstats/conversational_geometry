from __future__ import annotations

import argparse
import ast
from pathlib import Path
from typing import Any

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
    parser = argparse.ArgumentParser(description="Interview top-changed heads from a paired attention probe CSV.")
    parser.add_argument("--paired-diff-csv", required=True, help="Path to *_paired_diff.csv from probe_attention.py")
    parser.add_argument(
        "--metric",
        choices=sorted(METRIC_CHOICES),
        default="punctuation",
        help="Which delta metric to rank heads by",
    )
    parser.add_argument("--pair-label", help="Restrict to one session/pair label")
    parser.add_argument("--turn-index", type=int, help="Restrict to one 0-based turn index")
    parser.add_argument("--probe-kind", choices=["reencode", "generation"], help="Restrict to one probe kind")
    parser.add_argument("--probe-step", type=int, help="Restrict to one probe step")
    parser.add_argument("--top-n", type=int, default=8, help="How many heads to print")
    parser.add_argument(
        "--sort-by-absolute",
        action="store_true",
        help="Rank by absolute delta magnitude instead of signed delta",
    )
    parser.add_argument(
        "--output",
        help="Optional text report output path. If omitted, prints to stdout only.",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    df = pd.read_csv(args.paired_diff_csv)
    df = _apply_filters(
        df,
        pair_label=args.pair_label,
        turn_index=args.turn_index,
        probe_kind=args.probe_kind,
        probe_step=args.probe_step,
    )
    if df.empty:
        raise SystemExit("No rows matched the requested filters.")

    metric_column = METRIC_CHOICES[args.metric]
    grouped = _rank_heads(df, metric_column=metric_column, sort_by_absolute=args.sort_by_absolute)
    if grouped.empty:
        raise SystemExit("No grouped head rows available after ranking.")

    top_heads = grouped.head(max(1, args.top_n))
    lines = _render_report(
        top_heads=top_heads,
        raw_df=df,
        metric_column=metric_column,
        sort_by_absolute=args.sort_by_absolute,
    )
    report = "\n".join(lines)
    print(report)

    if args.output:
        output_path = Path(args.output)
        output_path.write_text(report + "\n")
        print(f"\nWrote {output_path}")


def _apply_filters(
    df: pd.DataFrame,
    *,
    pair_label: str | None,
    turn_index: int | None,
    probe_kind: str | None,
    probe_step: int | None,
) -> pd.DataFrame:
    filtered = df.copy()
    if pair_label is not None:
        filtered = filtered[filtered["pair_label"] == pair_label]
    if turn_index is not None:
        filtered = filtered[filtered["turn_index"] == turn_index]
    if probe_kind is not None:
        filtered = filtered[filtered["probe_kind"] == probe_kind]
    if probe_step is not None:
        filtered = filtered[filtered["probe_step"] == probe_step]
    return filtered


def _rank_heads(df: pd.DataFrame, *, metric_column: str, sort_by_absolute: bool) -> pd.DataFrame:
    summary_rows: list[dict[str, Any]] = []
    for (pair_label, turn_index, probe_kind, probe_step, layer, head), group in df.groupby(
        ["pair_label", "turn_index", "probe_kind", "probe_step", "layer", "head"],
        sort=False,
    ):
        metric = group[metric_column]
        summary_rows.append(
            {
                "pair_label": pair_label,
                "turn_index": int(turn_index),
                "probe_kind": probe_kind,
                "probe_step": int(probe_step),
                "layer": int(layer),
                "head": int(head),
                "rows": int(len(group)),
                "mean_metric": float(metric.mean()),
                "mean_abs_metric": float(metric.abs().mean()),
                "max_abs_metric": float(metric.abs().max()),
            }
        )

    grouped = pd.DataFrame(summary_rows)
    sort_column = "mean_abs_metric" if sort_by_absolute else "mean_metric"
    ascending = False
    if not sort_by_absolute:
        ascending = False
    grouped = grouped.sort_values(sort_column, ascending=ascending, kind="stable")
    return grouped


def _render_report(
    *,
    top_heads: pd.DataFrame,
    raw_df: pd.DataFrame,
    metric_column: str,
    sort_by_absolute: bool,
) -> list[str]:
    metric_title = metric_column.replace("_delta", "").replace("_", " ")
    lines = [
        "Top Changed Heads",
        f"Ranking metric: {metric_title}" + (" (absolute)" if sort_by_absolute else ""),
        f"Rows considered: {len(raw_df)}",
        "",
    ]

    for index, row in enumerate(top_heads.itertuples(index=False), start=1):
        subset = raw_df[
            (raw_df["pair_label"] == row.pair_label)
            & (raw_df["turn_index"] == row.turn_index)
            & (raw_df["probe_kind"] == row.probe_kind)
            & (raw_df["probe_step"] == row.probe_step)
            & (raw_df["layer"] == row.layer)
            & (raw_df["head"] == row.head)
        ].copy()
        if subset.empty:
            continue
        detail = subset.iloc[0]
        lines.extend(
            _render_head_block(
                rank=index,
                detail=detail,
                metric_column=metric_column,
                mean_metric=float(row.mean_metric),
                mean_abs_metric=float(row.mean_abs_metric),
            )
        )
        lines.append("")
    return lines


def _render_head_block(
    *,
    rank: int,
    detail: pd.Series,
    metric_column: str,
    mean_metric: float,
    mean_abs_metric: float,
) -> list[str]:
    injection_tokens = _parse_literal_list(detail["top_tokens_injection"])
    control_tokens = _parse_literal_list(detail["top_tokens_control"])
    injection_weights = _parse_literal_list(detail["top_token_weights_injection"])
    control_weights = _parse_literal_list(detail["top_token_weights_control"])

    title = (
        f"{rank}. {detail['pair_label']} | turn {int(detail['turn_index']) + 1} | "
        f"{detail['probe_kind']} step {int(detail['probe_step'])} | "
        f"layer {int(detail['layer'])} head {int(detail['head'])}"
    )
    lines = [
        title,
        f"  delta {metric_column}: {float(detail[metric_column]):+.6f}",
        f"  grouped mean delta: {mean_metric:+.6f} | grouped mean abs delta: {mean_abs_metric:.6f}",
        "  injection:",
        (
            "    punctuation={:.6f} recent={:.6f} entropy={:.6f} max={:.6f}".format(
                float(detail["punctuation_attention_mass_injection"]),
                float(detail["recent_attention_mass_injection"]),
                float(detail["attention_entropy_injection"]),
                float(detail["max_attention_injection"]),
            )
        ),
        "    top tokens: " + _format_tokens(injection_tokens, injection_weights),
        "  control:",
        (
            "    punctuation={:.6f} recent={:.6f} entropy={:.6f} max={:.6f}".format(
                float(detail["punctuation_attention_mass_control"]),
                float(detail["recent_attention_mass_control"]),
                float(detail["attention_entropy_control"]),
                float(detail["max_attention_control"]),
            )
        ),
        "    top tokens: " + _format_tokens(control_tokens, control_weights),
    ]
    return lines


def _parse_literal_list(raw: Any) -> list[Any]:
    if isinstance(raw, list):
        return raw
    if pd.isna(raw):
        return []
    text = str(raw).strip()
    if not text:
        return []
    try:
        parsed = ast.literal_eval(text)
    except (ValueError, SyntaxError):
        return [text]
    return parsed if isinstance(parsed, list) else [parsed]


def _format_tokens(tokens: list[Any], weights: list[Any]) -> str:
    parts: list[str] = []
    for token, weight in zip(tokens, weights):
        parts.append(f"{repr(str(token))}:{float(weight):.3f}")
    return ", ".join(parts) if parts else "(none)"


if __name__ == "__main__":
    main()
