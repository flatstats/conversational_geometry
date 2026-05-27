from __future__ import annotations

import argparse
import ast
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import pandas as pd


STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "because", "but", "by", "can", "do", "does",
    "for", "from", "had", "has", "have", "how", "i", "if", "in", "into", "is", "it", "its",
    "just", "like", "me", "more", "my", "not", "of", "on", "or", "so", "that", "the", "their",
    "them", "there", "they", "this", "to", "was", "we", "what", "when", "where", "which", "while",
    "who", "why", "with", "you", "your", "im", "dont", "did", "didnt", "ive", "wasnt", "cant",
    "could", "would", "should", "than", "then", "too", "very", "really", "still", "almost",
    "assistant", "user", "system", "header", "start", "end", "begin", "text", "eot", "id",
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Measure whether later-layer attended content tokens recur in later assistant outputs."
    )
    parser.add_argument(
        "--paired-diff-csv",
        action="append",
        required=True,
        help="Path to one or more *_paired_diff.csv files.",
    )
    parser.add_argument(
        "--min-layer",
        type=int,
        default=16,
        help="Only analyze heads at or above this layer.",
    )
    parser.add_argument(
        "--min-punctuation-delta",
        type=float,
        default=0.0,
        help="Only include rows with at least this punctuation delta.",
    )
    parser.add_argument(
        "--top-n",
        type=int,
        default=25,
        help="How many recurrent tokens to print in the summary.",
    )
    parser.add_argument(
        "--output-dir",
        help="Optional directory for detailed and summary CSVs.",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    detail_rows: list[dict[str, Any]] = []

    for raw_path in args.paired_diff_csv:
        path = Path(raw_path)
        df = pd.read_csv(path)
        filtered = df[
            (df["layer"] >= args.min_layer)
            & (df["punctuation_attention_mass_delta"] >= args.min_punctuation_delta)
        ].copy()
        for row in filtered.itertuples(index=False):
            detail_rows.extend(_rows_for_probe_row(row, source_csv=str(path)))

    detail_df = pd.DataFrame(detail_rows)
    if detail_df.empty:
        raise SystemExit("No qualifying later-layer token rows found.")

    summary_df = _summarize_tokens(detail_df).head(args.top_n)
    print("Token Follow-Through Summary")
    print(summary_df.to_string(index=False))

    if args.output_dir:
        output_dir = Path(args.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        detail_path = output_dir / "token_followthrough_detail.csv"
        summary_path = output_dir / "token_followthrough_summary.csv"
        detail_df.to_csv(detail_path, index=False)
        summary_df.to_csv(summary_path, index=False)
        print(f"\nWrote {detail_path}")
        print(f"Wrote {summary_path}")


def _rows_for_probe_row(row: Any, *, source_csv: str) -> list[dict[str, Any]]:
    injection_counts = _future_assistant_token_counts(Path(row.run_dir_injection), after_turn_index=int(row.turn_index))
    control_counts = _future_assistant_token_counts(Path(row.run_dir_control), after_turn_index=int(row.turn_index))

    rows: list[dict[str, Any]] = []
    for condition, raw_tokens, raw_weights, future_counts in [
        ("injection", row.top_tokens_injection, row.top_token_weights_injection, injection_counts),
        ("control", row.top_tokens_control, row.top_token_weights_control, control_counts),
    ]:
        for token, weight in zip(_parse_literal_list(raw_tokens), _parse_float_list(raw_weights)):
            normalized = _normalize_token(token)
            if not normalized:
                continue
            rows.append(
                {
                    "source_csv": source_csv,
                    "pair_label": row.pair_label,
                    "turn_index": int(row.turn_index),
                    "turn_number": int(row.turn_index) + 1,
                    "layer": int(row.layer),
                    "head": int(row.head),
                    "condition": condition,
                    "token": token,
                    "normalized_token": normalized,
                    "token_weight": float(weight),
                    "punctuation_attention_mass_delta": float(row.punctuation_attention_mass_delta),
                    "future_assistant_count": int(future_counts.get(normalized, 0)),
                }
            )
    return rows


def _future_assistant_token_counts(run_dir: Path, *, after_turn_index: int) -> Counter:
    summary = json.loads((run_dir / "summary.json").read_text())
    texts = [
        turn["assistant_text"]
        for turn in summary.get("turns", [])
        if int(turn["turn_index"]) > after_turn_index
    ]
    normalized_tokens = [_normalize_token(token) for token in re.findall(r"[A-Za-z']+", " ".join(texts))]
    normalized_tokens = [token for token in normalized_tokens if token]
    return Counter(normalized_tokens)


def _summarize_tokens(detail_df: pd.DataFrame) -> pd.DataFrame:
    grouped = detail_df.groupby(["pair_label", "normalized_token", "condition"], dropna=False).agg(
        token_examples=("token", lambda s: ", ".join(pd.unique(s.astype(str))[:4])),
        heads_present=("head", "nunique"),
        layers_present=("layer", "nunique"),
        total_weight=("token_weight", "sum"),
        max_weight=("token_weight", "max"),
        future_assistant_count=("future_assistant_count", "max"),
    )
    pivot = grouped.unstack("condition", fill_value=0)
    pivot.columns = ["_".join(column).strip("_") for column in pivot.columns.to_flat_index()]
    pivot = pivot.reset_index()

    rows: list[dict[str, Any]] = []
    for row in pivot.itertuples(index=False):
        inj_weight = getattr(row, "total_weight_injection", 0.0)
        ctrl_weight = getattr(row, "total_weight_control", 0.0)
        inj_future = getattr(row, "future_assistant_count_injection", 0)
        ctrl_future = getattr(row, "future_assistant_count_control", 0)
        rows.append(
            {
                "pair_label": row.pair_label,
                "normalized_token": row.normalized_token,
                "injection_weight": inj_weight,
                "control_weight": ctrl_weight,
                "weight_delta": inj_weight - ctrl_weight,
                "injection_future_count": inj_future,
                "control_future_count": ctrl_future,
                "future_count_delta": inj_future - ctrl_future,
                "combined_signal": (inj_weight - ctrl_weight) * max(1, inj_future - ctrl_future),
                "token_examples_injection": getattr(row, "token_examples_injection", ""),
                "token_examples_control": getattr(row, "token_examples_control", ""),
                "heads_present_injection": getattr(row, "heads_present_injection", 0),
                "heads_present_control": getattr(row, "heads_present_control", 0),
            }
        )

    summary_df = pd.DataFrame(rows)
    return summary_df.sort_values(
        ["future_count_delta", "weight_delta", "heads_present_injection"],
        ascending=[False, False, False],
        kind="stable",
    )


def _normalize_token(token: str) -> str:
    if "<|" in token or "|>" in token or token.startswith("["):
        return ""
    cleaned = token.strip().replace("Ġ", "").replace("▁", "").replace("Ċ", " ")
    cleaned = re.sub(r"[^A-Za-z']+", " ", cleaned).strip().lower()
    if not cleaned or cleaned in STOPWORDS or len(cleaned) < 4:
        return ""
    return cleaned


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
    return [float(item) for item in _parse_literal_list(raw)]


if __name__ == "__main__":
    main()
