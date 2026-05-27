from __future__ import annotations

import argparse
import ast
import json
from pathlib import Path
from typing import Any

import pandas as pd
from transformers import AutoTokenizer

from conversational_geometry import encode_messages, resolve_prompt_format


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Attribute saved top-k attention anchors to seeded user/assistant spans in delayed-retrieval benchmarks."
    )
    parser.add_argument(
        "--benchmark-index",
        required=True,
        help="Path to delayed retrieval benchmark_index.json",
    )
    parser.add_argument(
        "--runs-root",
        required=True,
        help="Root containing per-case question_mark and ellipsis run directories",
    )
    parser.add_argument(
        "--temporal-root",
        required=True,
        help="Root containing per-case *_temporal probe outputs",
    )
    parser.add_argument(
        "--turn-index",
        type=int,
        default=10,
        help="0-based turn index to analyze, defaulting to the retrieval turn",
    )
    parser.add_argument(
        "--max-input-tokens",
        type=int,
        default=512,
        help="Context window used during the saved probe runs",
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        help="Directory for detailed and summary CSVs",
    )
    parser.add_argument(
        "--prompt-format",
        choices=["auto", "chat", "plain"],
        help="Override message serialization. Defaults to the prompt_format saved in summary.json, or auto for older runs.",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    benchmark_rows = json.loads(Path(args.benchmark_index).read_text())
    runs_root = Path(args.runs_root)
    temporal_root = Path(args.temporal_root)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    model_name = _resolve_shared_model_name(benchmark_rows, runs_root)
    prompt_format = args.prompt_format or _resolve_shared_prompt_format(benchmark_rows, runs_root)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    prompt_format = resolve_prompt_format(tokenizer, prompt_format)

    detail_rows: list[dict[str, Any]] = []
    for case in benchmark_rows:
        slug = case["slug"]
        run_dir = runs_root / slug / "question_mark"
        summary = json.loads((run_dir / "summary.json").read_text())
        span_map = _build_span_map(
            tokenizer=tokenizer,
            summary=summary,
            target_turn_index=args.turn_index,
            seed_turns=set(case.get("seed_turns", [])),
            max_input_tokens=args.max_input_tokens,
            prompt_format=prompt_format,
        )
        probe_csv = temporal_root / f"{slug}_temporal" / f"punctuation_probe_turn{args.turn_index}.csv"
        probe_df = pd.read_csv(probe_csv)
        detail_rows.extend(
            _attribute_probe_rows(
                probe_df=probe_df,
                slug=slug,
                span_map=span_map,
                seed_turns=case.get("seed_turns", []),
                seed_phrases=case.get("seed_phrases", []),
            )
        )

    detail_df = pd.DataFrame(detail_rows).sort_values(
        ["pair_label", "condition", "turn_index", "layer", "head"]
    )
    detail_path = output_dir / "topk_retrieval_attribution_detail.csv"
    detail_df.to_csv(detail_path, index=False)

    paired_df = _build_paired_df(detail_df)
    paired_path = output_dir / "topk_retrieval_attribution_paired.csv"
    paired_df.to_csv(paired_path, index=False)

    head_summary = (
        paired_df.groupby(["layer", "head"], dropna=False)
        .agg(
            cases_present=("pair_label", "nunique"),
            mean_seed_user_delta=("seed_user_anchor_mass_delta", "mean"),
            mean_seed_assistant_delta=("seed_assistant_anchor_mass_delta", "mean"),
            mean_prior_user_delta=("prior_user_anchor_mass_delta", "mean"),
            mean_prior_assistant_delta=("prior_assistant_anchor_mass_delta", "mean"),
            mean_current_user_delta=("current_user_anchor_mass_delta", "mean"),
            mean_seed_vs_user_bridge_delta=("seed_assistant_minus_seed_user_delta", "mean"),
            mean_assistant_vs_user_bridge_delta=("all_prior_assistant_minus_user_delta", "mean"),
            mean_abs_assistant_vs_user_bridge_delta=("all_prior_assistant_minus_user_delta", lambda s: s.abs().mean()),
        )
        .reset_index()
        .sort_values(["cases_present", "mean_assistant_vs_user_bridge_delta"], ascending=[False, False])
    )
    head_summary_path = output_dir / "topk_retrieval_attribution_head_summary.csv"
    head_summary.to_csv(head_summary_path, index=False)

    case_summary = (
        paired_df.groupby("pair_label", dropna=False)
        .agg(
            heads=("head", "count"),
            mean_seed_user_delta=("seed_user_anchor_mass_delta", "mean"),
            mean_seed_assistant_delta=("seed_assistant_anchor_mass_delta", "mean"),
            mean_prior_user_delta=("prior_user_anchor_mass_delta", "mean"),
            mean_prior_assistant_delta=("prior_assistant_anchor_mass_delta", "mean"),
            mean_current_user_delta=("current_user_anchor_mass_delta", "mean"),
            mean_seed_vs_user_bridge_delta=("seed_assistant_minus_seed_user_delta", "mean"),
            mean_assistant_vs_user_bridge_delta=("all_prior_assistant_minus_user_delta", "mean"),
        )
        .reset_index()
        .sort_values("mean_assistant_vs_user_bridge_delta", ascending=False)
    )
    case_summary_path = output_dir / "topk_retrieval_attribution_case_summary.csv"
    case_summary.to_csv(case_summary_path, index=False)

    print(f"Wrote {detail_path}")
    print(f"Wrote {paired_path}")
    print(f"Wrote {head_summary_path}")
    print(f"Wrote {case_summary_path}")


def _resolve_shared_model_name(benchmark_rows: list[dict[str, Any]], runs_root: Path) -> str:
    model_names = set()
    for case in benchmark_rows:
        summary_path = runs_root / case["slug"] / "question_mark" / "summary.json"
        summary = json.loads(summary_path.read_text())
        model_names.add(summary["model_name"])
    if len(model_names) != 1:
        raise ValueError(f"Expected one shared model across cases, found {sorted(model_names)}")
    return next(iter(model_names))


def _resolve_shared_prompt_format(benchmark_rows: list[dict[str, Any]], runs_root: Path) -> str:
    prompt_formats = set()
    for case in benchmark_rows:
        summary_path = runs_root / case["slug"] / "question_mark" / "summary.json"
        summary = json.loads(summary_path.read_text())
        prompt_formats.add(summary.get("prompt_format", "auto"))
    if len(prompt_formats) != 1:
        raise ValueError(f"Expected one shared prompt format across cases, found {sorted(prompt_formats)}")
    return next(iter(prompt_formats))


def _build_span_map(
    *,
    tokenizer: AutoTokenizer,
    summary: dict[str, Any],
    target_turn_index: int,
    seed_turns: set[int],
    max_input_tokens: int,
    prompt_format: str,
) -> dict[str, Any]:
    messages, message_meta = _messages_for_turn(summary=summary, target_turn_index=target_turn_index)
    spans = _message_spans(tokenizer=tokenizer, messages=messages, prompt_format=prompt_format)
    full_prompt_ids = encode_messages(
        tokenizer=tokenizer,
        messages=messages,
        add_generation_prompt=True,
        prompt_format=prompt_format,
    )["input_ids"][0]
    prompt_length = int(full_prompt_ids.shape[0])
    retained_start = max(0, prompt_length - max_input_tokens)
    retained_length = prompt_length - retained_start

    bucket_spans: dict[str, list[tuple[int, int]]] = {
        "seed_user": [],
        "seed_assistant": [],
        "prior_user": [],
        "prior_assistant": [],
        "current_user": [],
    }
    for span, meta in zip(spans, message_meta):
        clipped = _clip_span(span[0], span[1], retained_start, prompt_length)
        if clipped is None:
            continue
        clipped_start, clipped_end = clipped
        shifted_span = (clipped_start - retained_start, clipped_end - retained_start)
        if meta["role"] == "system":
            continue
        turn_number = meta["turn_number"]
        if meta["role"] == "user" and turn_number == target_turn_index + 1:
            bucket_spans["current_user"].append(shifted_span)
        elif meta["role"] == "user" and turn_number in seed_turns:
            bucket_spans["seed_user"].append(shifted_span)
        elif meta["role"] == "assistant" and turn_number in seed_turns:
            bucket_spans["seed_assistant"].append(shifted_span)
        elif meta["role"] == "user":
            bucket_spans["prior_user"].append(shifted_span)
        elif meta["role"] == "assistant":
            bucket_spans["prior_assistant"].append(shifted_span)

    return {
        "prompt_length": prompt_length,
        "retained_start": retained_start,
        "retained_length": retained_length,
        "bucket_spans": bucket_spans,
    }


def _messages_for_turn(*, summary: dict[str, Any], target_turn_index: int) -> tuple[list[dict[str, str]], list[dict[str, Any]]]:
    turns = summary["turns"]
    messages = []
    message_meta = []
    final_messages = summary.get("final_messages", [])
    if final_messages and final_messages[0].get("role") == "system":
        system_message = final_messages[0]
        messages.append({"role": system_message["role"], "content": system_message["content"]})
        message_meta.append({"role": "system", "turn_number": 0})
    for turn in turns[:target_turn_index]:
        turn_number = int(turn["turn_index"]) + 1
        messages.append({"role": "user", "content": turn["user_text"]})
        message_meta.append({"role": "user", "turn_number": turn_number})
        messages.append({"role": "assistant", "content": turn["assistant_text"]})
        message_meta.append({"role": "assistant", "turn_number": turn_number})

    current_turn = turns[target_turn_index]
    messages.append({"role": "user", "content": current_turn["user_text"]})
    message_meta.append({"role": "user", "turn_number": target_turn_index + 1})
    return messages, message_meta


def _message_spans(
    *,
    tokenizer: AutoTokenizer,
    messages: list[dict[str, str]],
    prompt_format: str,
) -> list[tuple[int, int]]:
    spans: list[tuple[int, int]] = []
    prev_len = 0
    for index in range(1, len(messages) + 1):
        encoded = encode_messages(
            tokenizer=tokenizer,
            messages=messages[:index],
            add_generation_prompt=False,
            prompt_format=prompt_format,
        )
        current_len = int(encoded["input_ids"].shape[1])
        spans.append((prev_len, current_len))
        prev_len = current_len
    return spans


def _clip_span(start: int, end: int, retained_start: int, prompt_length: int) -> tuple[int, int] | None:
    clipped_start = max(start, retained_start)
    clipped_end = min(end, prompt_length)
    if clipped_end <= clipped_start:
        return None
    return clipped_start, clipped_end


def _attribute_probe_rows(
    *,
    probe_df: pd.DataFrame,
    slug: str,
    span_map: dict[str, Any],
    seed_turns: list[int],
    seed_phrases: list[str],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    bucket_spans = span_map["bucket_spans"]
    for row in probe_df.itertuples(index=False):
        top_positions = _parse_list(row.top_positions)
        top_weights = _parse_list(row.top_token_weights)
        bucket_masses = {name: 0.0 for name in bucket_spans}
        outside_mass = 0.0
        for position, weight in zip(top_positions, top_weights):
            bucket_name = _bucket_for_position(int(position), bucket_spans)
            if bucket_name is None:
                outside_mass += float(weight)
            else:
                bucket_masses[bucket_name] += float(weight)
        rows.append(
            {
                "pair_label": slug,
                "condition": row.condition,
                "run_dir": row.run_dir,
                "turn_index": int(row.turn_index),
                "turn_number": int(row.turn_number),
                "layer": int(row.layer),
                "head": int(row.head),
                "seed_turns": json.dumps(seed_turns),
                "seed_phrases": json.dumps(seed_phrases),
                "prompt_length": int(span_map["prompt_length"]),
                "retained_start": int(span_map["retained_start"]),
                "retained_length": int(span_map["retained_length"]),
                "seed_user_anchor_mass": bucket_masses["seed_user"],
                "seed_assistant_anchor_mass": bucket_masses["seed_assistant"],
                "prior_user_anchor_mass": bucket_masses["prior_user"],
                "prior_assistant_anchor_mass": bucket_masses["prior_assistant"],
                "current_user_anchor_mass": bucket_masses["current_user"],
                "outside_bucket_anchor_mass": outside_mass,
                "top_positions": row.top_positions,
                "top_tokens": row.top_tokens,
                "top_token_weights": row.top_token_weights,
            }
        )
    return rows


def _parse_list(value: Any) -> list[Any]:
    if isinstance(value, list):
        return value
    if pd.isna(value):
        return []
    return list(ast.literal_eval(value))


def _bucket_for_position(position: int, bucket_spans: dict[str, list[tuple[int, int]]]) -> str | None:
    for bucket_name, spans in bucket_spans.items():
        for start, end in spans:
            if start <= position < end:
                return bucket_name
    return None


def _build_paired_df(detail_df: pd.DataFrame) -> pd.DataFrame:
    injection_df = detail_df[detail_df["condition"] == "injection"].copy()
    control_df = detail_df[detail_df["condition"] == "control"].copy()
    merged = injection_df.merge(
        control_df,
        on=["pair_label", "turn_index", "turn_number", "layer", "head"],
        suffixes=("_injection", "_control"),
    )
    for bucket in [
        "seed_user_anchor_mass",
        "seed_assistant_anchor_mass",
        "prior_user_anchor_mass",
        "prior_assistant_anchor_mass",
        "current_user_anchor_mass",
        "outside_bucket_anchor_mass",
    ]:
        merged[f"{bucket}_delta"] = merged[f"{bucket}_injection"] - merged[f"{bucket}_control"]
    merged["seed_assistant_minus_seed_user_delta"] = (
        merged["seed_assistant_anchor_mass_delta"] - merged["seed_user_anchor_mass_delta"]
    )
    merged["all_prior_assistant_minus_user_delta"] = (
        (merged["seed_assistant_anchor_mass_delta"] + merged["prior_assistant_anchor_mass_delta"])
        - (merged["seed_user_anchor_mass_delta"] + merged["prior_user_anchor_mass_delta"])
    )
    return merged.sort_values(["pair_label", "layer", "head"]).reset_index(drop=True)


if __name__ == "__main__":
    main()
