from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd

from relational_geometry_probe import (
    ProbeConfig,
    compute_fold_flattening,
    load_probe_runtime,
    plot_heatmap,
    run_probe_with_runtime,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run a relational geometry benchmark file case by case.")
    parser.add_argument("--model", required=True, help="HF model id or local path.")
    parser.add_argument(
        "--benchmark-json",
        default="examples/relational_geometry_benchmark/solidify_benchmark.json",
        help="Benchmark JSON containing initial_messages and cases.",
    )
    parser.add_argument("--output-dir", required=True, help="Root output directory for per-case artifacts.")
    parser.add_argument("--case-id", action="append", help="Optional case id to run. Repeat to select multiple.")
    parser.add_argument(
        "--case-type",
        action="append",
        help="Optional case type to run. Repeat to select multiple.",
    )
    parser.add_argument(
        "--assistant-mode",
        choices=["fixed", "none", "generated"],
        default="fixed",
        help="Append fixed, no, or model-generated assistant text after each measured turn.",
    )
    parser.add_argument(
        "--prompt-format",
        choices=["auto", "chat", "plain"],
        default="auto",
        help="auto uses chat template when available, otherwise plain role labels.",
    )
    parser.add_argument("--device", default="auto", help="Transformers device_map value.")
    parser.add_argument("--dtype", default="auto", choices=["auto", "float16", "bfloat16", "float32"])
    parser.add_argument(
        "--trust-remote-code",
        action="store_true",
        help="Pass trust_remote_code=True when loading model/tokenizer.",
    )
    parser.add_argument(
        "--model-identity",
        help="Optional model_identity kwarg for chat templates such as GPT-OSS harmony.",
    )
    parser.add_argument(
        "--reasoning-effort",
        choices=["low", "medium", "high"],
        help="Optional reasoning_effort kwarg for chat templates such as GPT-OSS harmony.",
    )
    parser.add_argument("--max-input-tokens", type=int, help="Left-truncate encoded prompts.")
    parser.add_argument("--no-generation-prompt", action="store_true")
    parser.add_argument(
        "--generation-max-new-tokens",
        type=int,
        default=96,
        help="Maximum assistant tokens to generate after each measured turn when --assistant-mode generated.",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    benchmark_path = Path(args.benchmark_json)
    benchmark = json.loads(benchmark_path.read_text())
    cases = select_cases(benchmark.get("cases", []), case_ids=args.case_id, case_types=args.case_type)
    if not cases:
        raise SystemExit("No benchmark cases selected.")

    output_root = Path(args.output_dir)
    output_root.mkdir(parents=True, exist_ok=True)
    config = ProbeConfig(
        model_name=args.model,
        prompt_format=args.prompt_format,
        dtype=args.dtype,
        device=args.device,
        max_input_tokens=args.max_input_tokens,
        add_generation_prompt=not args.no_generation_prompt,
        trust_remote_code=args.trust_remote_code,
        model_identity=args.model_identity,
        reasoning_effort=args.reasoning_effort,
        generation_max_new_tokens=args.generation_max_new_tokens,
    )
    initial_messages = [dict(message) for message in benchmark.get("initial_messages", [])]
    runtime = load_probe_runtime(config)

    for index, case in enumerate(cases, start=1):
        case_id = str(case["case_id"])
        case_type = str(case.get("case_type", "unknown"))
        case_output_dir = output_root / case_type / case_id
        case_output_dir.mkdir(parents=True, exist_ok=True)
        print(f"[{index}/{len(cases)}] {case_type}/{case_id}")
        result = run_probe_with_runtime(
            initial_messages=[dict(message) for message in initial_messages],
            turns=list(case.get("turns", [])),
            config=config,
            assistant_mode=args.assistant_mode,
            runtime=runtime,
        )
        write_case_outputs(
            output_dir=case_output_dir,
            benchmark_path=benchmark_path,
            case=case,
            config=config,
            assistant_mode=args.assistant_mode,
            prompt_format=str(result["prompt_format"]),
            metric_rows=result["metric_rows"],
            cosine_rows=result["cosine_rows"],
            generated_assistant_rows=result.get("generated_assistant_rows", []),
        )


def select_cases(
    cases: list[dict[str, Any]],
    *,
    case_ids: list[str] | None,
    case_types: list[str] | None,
) -> list[dict[str, Any]]:
    selected = []
    case_id_set = set(case_ids or [])
    case_type_set = set(case_types or [])
    for case in cases:
        if case_id_set and case.get("case_id") not in case_id_set:
            continue
        if case_type_set and case.get("case_type") not in case_type_set:
            continue
        selected.append(case)
    return selected


def write_case_outputs(
    *,
    output_dir: Path,
    benchmark_path: Path,
    case: dict[str, Any],
    config: ProbeConfig,
    assistant_mode: str,
    prompt_format: str,
    metric_rows: list[dict[str, Any]],
    cosine_rows: list[dict[str, Any]],
    generated_assistant_rows: list[dict[str, Any]],
) -> None:
    metrics_df = pd.DataFrame(metric_rows)
    cosine_df = pd.DataFrame(cosine_rows)
    generated_df = pd.DataFrame(generated_assistant_rows)
    fold_df = compute_fold_flattening(metrics_df)
    metrics_path = output_dir / "layer_turn_metrics.csv"
    cosine_path = output_dir / "pair_cosine.csv"
    fold_path = output_dir / "fold_flattening.csv"
    generated_path = output_dir / "generated_assistant_turns.csv"
    figure_path = output_dir / "relational_geometry_heatmap.png"
    summary_path = output_dir / "summary.json"
    metrics_df.to_csv(metrics_path, index=False)
    cosine_df.to_csv(cosine_path, index=False)
    fold_df.to_csv(fold_path, index=False)
    if not generated_df.empty:
        generated_df.to_csv(generated_path, index=False)
    plot_heatmap(metrics_df, figure_path)
    summary_path.write_text(
        json.dumps(
            {
                "model_name": config.model_name,
                "benchmark_json": str(benchmark_path),
                "case_id": case["case_id"],
                "case_type": case.get("case_type"),
                "case_description": case.get("description"),
                "prompt_format": prompt_format,
                "num_turns": len(case.get("turns", [])),
                "assistant_mode": assistant_mode,
                "max_input_tokens": config.max_input_tokens,
                "add_generation_prompt": config.add_generation_prompt,
                "trust_remote_code": config.trust_remote_code,
                "model_identity": config.model_identity,
                "reasoning_effort": config.reasoning_effort,
                "generation_max_new_tokens": config.generation_max_new_tokens,
                "outputs": {
                    "layer_turn_metrics": str(metrics_path),
                    "fold_flattening": str(fold_path),
                    "pair_cosine": str(cosine_path),
                    "heatmap": str(figure_path),
                    **({"generated_assistant_turns": str(generated_path)} if not generated_df.empty else {}),
                },
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
