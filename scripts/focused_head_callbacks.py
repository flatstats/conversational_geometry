from __future__ import annotations

import argparse
import ast
from pathlib import Path
from typing import Any

import pandas as pd


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Render per-case callback tokens for selected heads from paired probe outputs."
    )
    parser.add_argument(
        "--paired-diff-csv",
        action="append",
        required=True,
        help="Path to a *_paired_diff.csv file. Repeat for multiple cases.",
    )
    parser.add_argument(
        "--head",
        action="append",
        required=True,
        help="Head to inspect, formatted as LAYER:HEAD, e.g. 16:10. Repeat for multiple heads.",
    )
    parser.add_argument("--output", help="Optional text output path")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    df = _load_inputs(args.paired_diff_csv)
    selected_heads = [_parse_head(value) for value in args.head]
    lines: list[str] = []

    for layer, head in selected_heads:
        subset = df[(df["layer"] == layer) & (df["head"] == head)].copy()
        if subset.empty:
            lines.append(f"Layer {layer} head {head}: no rows found")
            lines.append("")
            continue
        subset = subset.sort_values(["pair_label", "turn_index", "probe_step"])
        lines.append(f"Layer {layer} Head {head}")
        lines.append("-" * 60)
        for row in subset.itertuples(index=False):
            lines.extend(_render_row(row))
            lines.append("")

    report = "\n".join(lines).rstrip() + "\n"
    print(report, end="")
    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(report)
        print(f"\nWrote {output_path}")


def _load_inputs(paths: list[str]) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for raw_path in paths:
        path = Path(raw_path)
        df = pd.read_csv(path)
        df["source_csv"] = str(path)
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def _parse_head(raw: str) -> tuple[int, int]:
    parts = raw.split(":")
    if len(parts) != 2:
        raise ValueError(f"Invalid head spec {raw!r}. Expected LAYER:HEAD.")
    return int(parts[0]), int(parts[1])


def _render_row(row: Any) -> list[str]:
    inj_tokens = _parse_literal_list(row.top_tokens_injection)
    ctrl_tokens = _parse_literal_list(row.top_tokens_control)
    inj_weights = _parse_float_list(row.top_token_weights_injection)
    ctrl_weights = _parse_float_list(row.top_token_weights_control)

    lines = [
        f"{row.pair_label} | turn {int(row.turn_index) + 1} | step {int(row.probe_step)}",
        (
            "  deltas: punctuation={:+.6f} recent={:+.6f} entropy={:+.6f} max={:+.6f}".format(
                float(row.punctuation_attention_mass_delta),
                float(row.recent_attention_mass_delta),
                float(row.attention_entropy_delta),
                float(row.max_attention_delta),
            )
        ),
        (
            "  injection: punctuation={:.6f} recent={:.6f} entropy={:.6f}".format(
                float(row.punctuation_attention_mass_injection),
                float(row.recent_attention_mass_injection),
                float(row.attention_entropy_injection),
            )
        ),
        "    " + _format_tokens(inj_tokens, inj_weights),
        (
            "  control:   punctuation={:.6f} recent={:.6f} entropy={:.6f}".format(
                float(row.punctuation_attention_mass_control),
                float(row.recent_attention_mass_control),
                float(row.attention_entropy_control),
            )
        ),
        "    " + _format_tokens(ctrl_tokens, ctrl_weights),
    ]
    return lines


def _parse_literal_list(raw: Any) -> list[str]:
    if pd.isna(raw):
        return []
    text = str(raw).strip()
    if not text:
        return []
    try:
        parsed = ast.literal_eval(text)
    except (ValueError, SyntaxError):
        return [text]
    if not isinstance(parsed, list):
        return [str(parsed)]
    return [str(item) for item in parsed]


def _parse_float_list(raw: Any) -> list[float]:
    values = _parse_literal_list(raw)
    return [float(value) for value in values]


def _format_tokens(tokens: list[str], weights: list[float]) -> str:
    return ", ".join(f"{repr(token)}:{weight:.3f}" for token, weight in zip(tokens, weights))


if __name__ == "__main__":
    main()
