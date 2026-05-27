from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run multi-turn punctuation probes, head interviews, and aggregate summaries for one paired case."
    )
    parser.add_argument("--pair-manifest", required=True, help="Manifest with exactly one paired case")
    parser.add_argument("--output-dir", required=True, help="Directory to write probe outputs into")
    parser.add_argument(
        "--turn-index",
        type=int,
        action="append",
        required=True,
        help="0-based turn index to probe. Repeat for multiple turns.",
    )
    parser.add_argument(
        "--mode",
        choices=["reencode_only", "first_k"],
        default="reencode_only",
        help="Probe mode passed through to probe_attention.py",
    )
    parser.add_argument("--k", type=int, default=8, help="Checkpoint count for --mode first_k")
    parser.add_argument("--capture-layers", help="Comma-separated layer indices to summarize")
    parser.add_argument("--device", default="auto", help="Transformers device_map value")
    parser.add_argument("--dtype", default="float16", choices=["auto", "float16", "bfloat16", "float32"])
    parser.add_argument("--max-input-tokens", type=int, default=512, help="Keep only the last N prompt tokens")
    parser.add_argument("--attention-summary-top-k", type=int, default=3, help="Top-k attended positions per head")
    parser.add_argument("--attention-recent-window", type=int, default=32, help="Recent-window size for summaries")
    parser.add_argument(
        "--attention-boundary-window",
        type=int,
        default=8,
        help="Left-edge retained-window size for boundary attention diagnostics",
    )
    parser.add_argument(
        "--interview-metric",
        choices=["punctuation", "recent", "entropy", "boundary", "max", "argmax"],
        default="punctuation",
        help="Ranking metric for per-turn head interview reports",
    )
    parser.add_argument("--interview-top-n", type=int, default=8, help="How many heads to print per turn")
    parser.add_argument(
        "--reuse-existing",
        action="store_true",
        help="Skip re-running probes when the per-turn paired diff file already exists",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    paired_diff_paths: list[Path] = []
    sorted_turns = sorted(set(args.turn_index))

    for turn_index in sorted_turns:
        stem = output_dir / f"punctuation_probe_turn{turn_index}"
        paired_diff_path = stem.with_name(f"{stem.name}_paired_diff.csv")
        interview_path = output_dir / f"head_interview_turn{turn_index}.txt"

        if not (args.reuse_existing and paired_diff_path.exists()):
            probe_cmd = [
                sys.executable,
                "scripts/probe_attention.py",
                "--pair-manifest",
                args.pair_manifest,
                "--output",
                str(stem.with_suffix(".csv")),
                "--mode",
                args.mode,
                "--k",
                str(args.k),
                "--turn-index",
                str(turn_index),
                "--max-input-tokens",
                str(args.max_input_tokens),
                "--dtype",
                args.dtype,
                "--device",
                args.device,
                "--attention-summary-top-k",
                str(args.attention_summary_top_k),
                "--attention-recent-window",
                str(args.attention_recent_window),
                "--attention-boundary-window",
                str(args.attention_boundary_window),
            ]
            if args.capture_layers:
                probe_cmd.extend(["--capture-layers", args.capture_layers])
            _run(probe_cmd)

        interview_cmd = [
            sys.executable,
            "scripts/interview_probe_heads.py",
            "--paired-diff-csv",
            str(paired_diff_path),
            "--metric",
            args.interview_metric,
            "--top-n",
            str(args.interview_top_n),
            "--output",
            str(interview_path),
        ]
        _run(interview_cmd)
        paired_diff_paths.append(paired_diff_path)

    aggregate_dir = output_dir / "aggregate"
    aggregate_cmd = [
        sys.executable,
        "scripts/aggregate_probe_heads.py",
        "--metric",
        args.interview_metric,
        "--output-dir",
        str(aggregate_dir),
    ]
    for paired_diff_path in paired_diff_paths:
        aggregate_cmd.extend(["--paired-diff-csv", str(paired_diff_path)])
    _run(aggregate_cmd)


def _run(cmd: list[str]) -> None:
    print("$ " + " ".join(cmd))
    env = dict(os.environ)
    src_path = str((Path(__file__).resolve().parent.parent / "src"))
    existing = env.get("PYTHONPATH")
    env["PYTHONPATH"] = src_path if not existing else f"{src_path}:{existing}"
    subprocess.run(cmd, check=True, env=env)


if __name__ == "__main__":
    main()
