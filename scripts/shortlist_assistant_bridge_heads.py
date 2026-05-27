from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Print and optionally save a compact shortlist of heads that shift toward prior assistant anchors."
    )
    parser.add_argument(
        "--paired-attribution-csv",
        required=True,
        help="Path to topk_retrieval_attribution_paired.csv",
    )
    parser.add_argument(
        "--min-assistant-delta",
        type=float,
        default=0.01,
        help="Minimum prior_assistant_anchor_mass_delta to keep a row",
    )
    parser.add_argument(
        "--min-punctuation-delta",
        type=float,
        default=0.0,
        help="Minimum punctuation_attention_mass_delta to keep a row",
    )
    parser.add_argument(
        "--top-n",
        type=int,
        default=40,
        help="Maximum number of rows to print/save",
    )
    parser.add_argument(
        "--output",
        help="Optional text file to save the shortlist",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    df = pd.read_csv(args.paired_attribution_csv)
    punctuation_column = "punctuation_attention_mass_delta" if "punctuation_attention_mass_delta" in df.columns else None
    recent_column = "recent_attention_mass_delta" if "recent_attention_mass_delta" in df.columns else None
    filtered = df[
        (df["prior_assistant_anchor_mass_delta"] >= args.min_assistant_delta)
        & (
            df[punctuation_column] >= args.min_punctuation_delta
            if punctuation_column is not None
            else True
        )
    ].copy()
    filtered = filtered.sort_values(
        [column for column in ["prior_assistant_anchor_mass_delta", punctuation_column] if column is not None],
        ascending=[False, False][: (2 if punctuation_column is not None else 1)],
    ).head(args.top_n)

    lines: list[str] = []
    lines.append("Assistant-Bridge Head Shortlist")
    lines.append(
        f"Rows: {len(filtered)} | min prior assistant delta: {args.min_assistant_delta:.3f} | "
        f"min punctuation delta: {args.min_punctuation_delta:.3f}"
    )
    lines.append("")
    for row in filtered.itertuples(index=False):
        lines.append(f"{row.pair_label} | layer {row.layer} head {row.head}")
        lines.append(
            f"  prior_assistant_delta={row.prior_assistant_anchor_mass_delta:+.6f} "
            f"prior_user_delta={row.prior_user_anchor_mass_delta:+.6f} "
            f"current_user_delta={row.current_user_anchor_mass_delta:+.6f}"
        )
        punctuation_text = "n/a" if punctuation_column is None else f"{getattr(row, punctuation_column):+.6f}"
        recent_text = "n/a" if recent_column is None else f"{getattr(row, recent_column):+.6f}"
        lines.append(f"  punctuation_delta={punctuation_text} recent_delta={recent_text}")
        lines.append(f"  injection top: {row.top_tokens_injection}")
        lines.append(f"  control top:   {row.top_tokens_control}")
        lines.append("")

    report = "\n".join(lines).rstrip() + "\n"
    print(report, end="")

    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(report)
        print(f"Wrote {output_path}")


if __name__ == "__main__":
    main()
