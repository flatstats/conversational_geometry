from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Scan paired benchmark summaries for exact assistant-output matches by turn."
    )
    parser.add_argument(
        "--paired-diff-csv",
        action="append",
        required=True,
        help="Path to a paired-diff CSV. Repeat for each temporal case to scan.",
    )
    parser.add_argument("--output-dir", required=True, help="Directory for exact-match CSV reports.")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    rows: list[dict[str, object]] = []

    for raw_path in args.paired_diff_csv:
        paired_diff_path = Path(raw_path)
        df = pd.read_csv(paired_diff_path, nrows=1)
        if df.empty:
            continue

        injection_dir = Path(str(df.loc[0, "run_dir_injection"]))
        control_dir = Path(str(df.loc[0, "run_dir_control"]))
        pair_label = str(df.loc[0, "pair_label"])
        benchmark = _benchmark_from_path(paired_diff_path)

        injection_summary = _read_summary(injection_dir)
        control_summary = _read_summary(control_dir)
        injection_turns = injection_summary.get("turns", [])
        control_turns = control_summary.get("turns", [])

        for turn_index in range(min(len(injection_turns), len(control_turns))):
            injection_text = str(injection_turns[turn_index].get("assistant_text", ""))
            control_text = str(control_turns[turn_index].get("assistant_text", ""))
            rows.append(
                {
                    "benchmark": benchmark,
                    "case_dir": paired_diff_path.parent.name,
                    "pair_label": pair_label,
                    "turn_index": turn_index,
                    "turn_number": turn_index + 1,
                    "same_output": injection_text == control_text,
                    "injection_len": len(injection_text),
                    "control_len": len(control_text),
                    "injection_preview": _preview(injection_text),
                    "control_preview": _preview(control_text),
                }
            )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    detail_df = pd.DataFrame(rows)
    detail_path = output_dir / "exact_output_match_by_turn.csv"
    summary_path = output_dir / "exact_output_match_summary.csv"
    detail_df.to_csv(detail_path, index=False)

    if detail_df.empty:
        summary_df = pd.DataFrame(columns=["benchmark", "case_dir", "pair_label", "matched_turns", "count"])
    else:
        summary_df = (
            detail_df[detail_df["same_output"]]
            .groupby(["benchmark", "case_dir", "pair_label"], as_index=False)
            .agg(
                matched_turns=("turn_index", lambda values: ",".join(str(int(value)) for value in values)),
                count=("turn_index", "count"),
            )
            .sort_values(["benchmark", "case_dir"], kind="stable")
        )
    summary_df.to_csv(summary_path, index=False)

    print(f"Wrote {detail_path}")
    print(f"Wrote {summary_path}")


def _read_summary(run_dir: Path) -> dict:
    return json.loads((run_dir / "summary.json").read_text())


def _benchmark_from_path(path: Path) -> str:
    text = str(path)
    if "delayed_retrieval_benchmark" in text:
        return "delayed_retrieval_benchmark"
    if "punctuation_benchmark" in text:
        return "punctuation_benchmark"
    return "unknown"


def _preview(text: str, limit: int = 140) -> str:
    return text[:limit].replace("\n", "\\n")


if __name__ == "__main__":
    main()
