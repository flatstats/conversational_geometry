from __future__ import annotations

import argparse
import ast
import json
import re
from pathlib import Path
from typing import Any

import pandas as pd


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Track watched tokens across full run summaries and optional probe head outputs."
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--pair-manifest", help="JSON manifest of paired runs")
    group.add_argument(
        "--run-dir",
        action="append",
        help="Run directories to scan directly. Repeat for multiple runs.",
    )
    parser.add_argument(
        "--watch-token",
        action="append",
        required=True,
        help="Token/word to watch. Repeat for multiple watch terms.",
    )
    parser.add_argument(
        "--paired-diff-csv",
        action="append",
        help="Optional *_paired_diff.csv files for linking watched tokens back to top-attending heads.",
    )
    parser.add_argument(
        "--output-dir",
        help="Optional directory for CSV outputs.",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    watch_terms = sorted({_normalize_term(token) for token in args.watch_token if _normalize_term(token)})
    if not watch_terms:
        raise SystemExit("No valid watch tokens were provided.")

    run_specs = _build_run_specs(pair_manifest=args.pair_manifest, run_dirs=args.run_dir or [])
    turn_rows = _collect_turn_rows(run_specs, watch_terms)
    turn_df = pd.DataFrame(turn_rows)
    summary_df = _summarize_watch_terms(turn_df)

    print("Watch Token Summary")
    print(summary_df.to_string(index=False))

    if args.paired_diff_csv:
        head_df = _collect_head_rows(args.paired_diff_csv, watch_terms)
        if not head_df.empty:
            head_summary = _summarize_head_rows(head_df)
            print("\nWatch Token Head Links")
            print(head_summary.to_string(index=False))
        else:
            head_summary = pd.DataFrame()
            print("\nWatch Token Head Links")
            print("No watched tokens appeared in the provided paired probe CSVs.")
    else:
        head_df = pd.DataFrame()
        head_summary = pd.DataFrame()

    if args.output_dir:
        output_dir = Path(args.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        turn_path = output_dir / "watch_token_turns.csv"
        summary_path = output_dir / "watch_token_summary.csv"
        turn_df.to_csv(turn_path, index=False)
        summary_df.to_csv(summary_path, index=False)
        print(f"\nWrote {turn_path}")
        print(f"Wrote {summary_path}")
        if not head_df.empty:
            head_detail_path = output_dir / "watch_token_head_links.csv"
            head_summary_path = output_dir / "watch_token_head_summary.csv"
            head_df.to_csv(head_detail_path, index=False)
            head_summary.to_csv(head_summary_path, index=False)
            print(f"Wrote {head_detail_path}")
            print(f"Wrote {head_summary_path}")


def _build_run_specs(*, pair_manifest: str | None, run_dirs: list[str]) -> list[dict[str, str]]:
    if pair_manifest:
        manifest = json.loads(Path(pair_manifest).read_text())
        if not isinstance(manifest, list) or not manifest:
            raise ValueError("Pair manifest must be a non-empty JSON list.")
        specs: list[dict[str, str]] = []
        for entry in manifest:
            label = entry.get("label") or Path(entry["injected_run_dir"]).name
            specs.append({"pair_label": label, "condition": "control", "run_dir": entry["baseline_run_dir"]})
            specs.append({"pair_label": label, "condition": "injection", "run_dir": entry["injected_run_dir"]})
        return specs

    return [
        {
            "pair_label": Path(run_dir).name,
            "condition": "single",
            "run_dir": run_dir,
        }
        for run_dir in run_dirs
    ]


def _collect_turn_rows(run_specs: list[dict[str, str]], watch_terms: list[str]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for spec in run_specs:
        summary = json.loads((Path(spec["run_dir"]) / "summary.json").read_text())
        for turn in summary.get("turns", []):
            assistant_counts = _token_counts(turn.get("assistant_text", ""))
            user_counts = _token_counts(turn.get("user_text", ""))
            for token in watch_terms:
                rows.append(
                    {
                        "pair_label": spec["pair_label"],
                        "condition": spec["condition"],
                        "run_dir": spec["run_dir"],
                        "turn_index": int(turn["turn_index"]),
                        "turn_number": int(turn["turn_index"]) + 1,
                        "watch_token": token,
                        "assistant_count": int(assistant_counts.get(token, 0)),
                        "user_count": int(user_counts.get(token, 0)),
                        "assistant_present": int(assistant_counts.get(token, 0) > 0),
                        "user_present": int(user_counts.get(token, 0) > 0),
                    }
                )
    return rows


def _summarize_watch_terms(turn_df: pd.DataFrame) -> pd.DataFrame:
    grouped = (
        turn_df.groupby(["pair_label", "watch_token", "condition"], dropna=False)
        .agg(
            assistant_total=("assistant_count", "sum"),
            assistant_turns=("assistant_present", "sum"),
            user_total=("user_count", "sum"),
            user_turns=("user_present", "sum"),
        )
        .reset_index()
    )
    pivot = grouped.pivot_table(
        index=["pair_label", "watch_token"],
        columns="condition",
        values=["assistant_total", "assistant_turns", "user_total", "user_turns"],
        fill_value=0,
        aggfunc="sum",
    )
    pivot.columns = ["_".join(column).strip("_") for column in pivot.columns.to_flat_index()]
    pivot = pivot.reset_index()

    rows: list[dict[str, Any]] = []
    for row in pivot.itertuples(index=False):
        rows.append(
            {
                "pair_label": row.pair_label,
                "watch_token": row.watch_token,
                "assistant_total_injection": getattr(row, "assistant_total_injection", 0),
                "assistant_total_control": getattr(row, "assistant_total_control", 0),
                "assistant_total_delta": getattr(row, "assistant_total_injection", 0)
                - getattr(row, "assistant_total_control", 0),
                "assistant_turns_injection": getattr(row, "assistant_turns_injection", 0),
                "assistant_turns_control": getattr(row, "assistant_turns_control", 0),
                "assistant_turns_delta": getattr(row, "assistant_turns_injection", 0)
                - getattr(row, "assistant_turns_control", 0),
                "user_total_injection": getattr(row, "user_total_injection", 0),
                "user_total_control": getattr(row, "user_total_control", 0),
            }
        )
    return pd.DataFrame(rows).sort_values(
        ["assistant_total_delta", "assistant_turns_delta", "pair_label"],
        ascending=[False, False, True],
        kind="stable",
    )


def _collect_head_rows(paths: list[str], watch_terms: list[str]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for raw_path in paths:
        path = Path(raw_path)
        df = pd.read_csv(path)
        for row in df.itertuples(index=False):
            injection_tokens = [_normalize_term(token) for token in _parse_literal_list(row.top_tokens_injection)]
            control_tokens = [_normalize_term(token) for token in _parse_literal_list(row.top_tokens_control)]
            for token in watch_terms:
                rows.append(
                    {
                        "source_csv": str(path),
                        "pair_label": row.pair_label,
                        "turn_index": int(row.turn_index),
                        "turn_number": int(row.turn_index) + 1,
                        "layer": int(row.layer),
                        "head": int(row.head),
                        "watch_token": token,
                        "token_in_injection_topk": int(token in injection_tokens),
                        "token_in_control_topk": int(token in control_tokens),
                        "punctuation_attention_mass_delta": float(row.punctuation_attention_mass_delta),
                        "recent_attention_mass_delta": float(row.recent_attention_mass_delta),
                    }
                )
    return pd.DataFrame(rows)


def _summarize_head_rows(head_df: pd.DataFrame) -> pd.DataFrame:
    return (
        head_df.groupby(["pair_label", "watch_token"], dropna=False)
        .agg(
            injection_head_hits=("token_in_injection_topk", "sum"),
            control_head_hits=("token_in_control_topk", "sum"),
            hit_delta=("token_in_injection_topk", lambda s: int(s.sum())),
            mean_punctuation_delta=("punctuation_attention_mass_delta", "mean"),
        )
        .reset_index()
        .assign(hit_delta=lambda df: df["injection_head_hits"] - df["control_head_hits"])
        .sort_values(["hit_delta", "injection_head_hits"], ascending=[False, False], kind="stable")
    )


def _token_counts(text: str) -> dict[str, int]:
    tokens = [_normalize_term(raw) for raw in re.findall(r"[A-Za-z']+", text)]
    counts: dict[str, int] = {}
    for token in tokens:
        if not token:
            continue
        counts[token] = counts.get(token, 0) + 1
    return counts


def _normalize_term(token: str) -> str:
    cleaned = token.strip().replace("Ġ", "").replace("▁", "").replace("Ċ", " ")
    if "<|" in cleaned or "|>" in cleaned or cleaned.startswith("["):
        return ""
    cleaned = re.sub(r"[^A-Za-z']+", " ", cleaned).strip().lower()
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


if __name__ == "__main__":
    main()
