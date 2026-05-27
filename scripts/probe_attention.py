from __future__ import annotations

import argparse
import json
import math
import string
import unicodedata
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from conversational_geometry import encode_messages, parse_capture_layers, resolve_prompt_format


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Probe compact attention summaries from completed runs.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--run-dir", help="Single run directory containing summary.json and traces.jsonl")
    group.add_argument("--pair-manifest", help="JSON manifest of paired control/injection run directories")
    parser.add_argument("--output", required=True, help="CSV path for detailed probe rows")
    parser.add_argument(
        "--mode",
        choices=["reencode_only", "first_k"],
        default="reencode_only",
        help="Probe only the pre-answer re-encode or the first K generation checkpoints per turn",
    )
    parser.add_argument(
        "--k",
        type=int,
        default=8,
        help="How many generation checkpoints to probe per turn when using --mode first_k",
    )
    parser.add_argument(
        "--turn-index",
        type=int,
        action="append",
        help="Restrict probing to one or more 0-based turn indices. Repeat the flag to select multiple turns.",
    )
    parser.add_argument("--capture-layers", help="Comma-separated layer indices to summarize")
    parser.add_argument(
        "--max-input-tokens",
        type=int,
        help="Keep only the last N prompt tokens when probing attention. Useful for very long conversations.",
    )
    parser.add_argument(
        "--prompt-format",
        choices=["auto", "chat", "plain"],
        help="Override message serialization. Defaults to the prompt_format saved in summary.json, or auto for older runs.",
    )
    parser.add_argument("--device", default="auto", help="Transformers device_map value")
    parser.add_argument("--dtype", default="auto", choices=["auto", "float16", "bfloat16", "float32"])
    parser.add_argument(
        "--attention-summary-top-k",
        type=int,
        default=3,
        help="How many top attended token positions to keep per head",
    )
    parser.add_argument(
        "--attention-recent-window",
        type=int,
        default=32,
        help="Window size used for recent-context attention mass",
    )
    parser.add_argument(
        "--attention-boundary-window",
        type=int,
        default=8,
        help=(
            "Window size used to report attention mass on the left edge of the retained prompt. "
            "Useful when --max-input-tokens clips the context."
        ),
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    run_specs = _build_run_specs(run_dir=args.run_dir, pair_manifest=args.pair_manifest)
    model_name = _resolve_shared_model_name(run_specs)
    prompt_format = args.prompt_format or _resolve_shared_prompt_format(run_specs)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    prompt_format = resolve_prompt_format(tokenizer, prompt_format)

    model_kwargs: dict[str, Any] = {
        "device_map": args.device,
        "attn_implementation": "eager",
    }
    if args.dtype != "auto":
        model_kwargs["torch_dtype"] = getattr(torch, args.dtype)
    model = AutoModelForCausalLM.from_pretrained(model_name, **model_kwargs)
    model.eval()

    requested_layers = parse_capture_layers(args.capture_layers)
    if requested_layers is None:
        layer_count = int(model.config.num_hidden_layers)
        requested_layers = (0, layer_count // 2, layer_count - 1)

    rows: list[dict[str, Any]] = []
    for spec in run_specs:
        rows.extend(
            _probe_run(
                run_dir=spec["run_dir"],
                pair_label=spec["pair_label"],
                condition=spec["condition"],
                mode=args.mode,
                k=args.k,
                requested_layers=requested_layers,
                tokenizer=tokenizer,
                model=model,
                prompt_format=prompt_format,
                top_k=args.attention_summary_top_k,
                recent_window=args.attention_recent_window,
                boundary_window=args.attention_boundary_window,
                selected_turns=set(args.turn_index or []),
                max_input_tokens=args.max_input_tokens,
            )
        )

    detail_df = pd.DataFrame(rows).sort_values(
        ["pair_label", "condition", "turn_index", "probe_step", "layer", "head"]
    )
    output_path = Path(args.output)
    detail_df.to_csv(output_path, index=False)
    print(f"Wrote {output_path}")

    if args.pair_manifest:
        paired_diff_path = output_path.with_name(f"{output_path.stem}_paired_diff{output_path.suffix}")
        summary_path = output_path.with_name(f"{output_path.stem}_summary{output_path.suffix}")
        _write_pair_differences(detail_df, paired_diff_path, summary_path)
        print(f"Wrote {paired_diff_path}")
        print(f"Wrote {summary_path}")


def _build_run_specs(*, run_dir: str | None, pair_manifest: str | None) -> list[dict[str, str]]:
    if run_dir:
        return [{"run_dir": run_dir, "pair_label": Path(run_dir).name, "condition": "single"}]

    manifest = json.loads(Path(pair_manifest).read_text())
    if not isinstance(manifest, list) or not manifest:
        raise ValueError("Pair manifest must be a non-empty JSON list.")

    run_specs: list[dict[str, str]] = []
    for entry in manifest:
        if not isinstance(entry, dict):
            raise ValueError("Each manifest entry must be a JSON object.")
        label = entry.get("label") or Path(entry["injected_run_dir"]).name
        run_specs.append(
            {
                "run_dir": entry["baseline_run_dir"],
                "pair_label": label,
                "condition": "control",
            }
        )
        run_specs.append(
            {
                "run_dir": entry["injected_run_dir"],
                "pair_label": label,
                "condition": "injection",
            }
        )
    return run_specs


def _resolve_shared_model_name(run_specs: list[dict[str, str]]) -> str:
    model_names = set()
    for spec in run_specs:
        summary = json.loads((Path(spec["run_dir"]) / "summary.json").read_text())
        model_names.add(summary["model_name"])
    if len(model_names) != 1:
        raise ValueError(f"Expected one shared model across probe runs, found: {sorted(model_names)}")
    return next(iter(model_names))


def _resolve_shared_prompt_format(run_specs: list[dict[str, str]]) -> str:
    prompt_formats = set()
    for spec in run_specs:
        summary = json.loads((Path(spec["run_dir"]) / "summary.json").read_text())
        prompt_formats.add(summary.get("prompt_format", "auto"))
    if len(prompt_formats) != 1:
        raise ValueError(f"Expected one shared prompt format across probe runs, found: {sorted(prompt_formats)}")
    return next(iter(prompt_formats))


def _probe_run(
    *,
    run_dir: str,
    pair_label: str,
    condition: str,
    mode: str,
    k: int,
    requested_layers: tuple[int, ...],
    tokenizer: AutoTokenizer,
    model: AutoModelForCausalLM,
    prompt_format: str,
    top_k: int,
    recent_window: int,
    boundary_window: int,
    selected_turns: set[int],
    max_input_tokens: int | None,
) -> list[dict[str, Any]]:
    run_path = Path(run_dir)
    summary = json.loads((run_path / "summary.json").read_text())
    turn_contexts = _reconstruct_turn_contexts(summary)
    generation_ids_by_turn = _load_generation_ids_by_turn(run_path)

    rows: list[dict[str, Any]] = []
    for turn_index, messages in enumerate(turn_contexts):
        if selected_turns and turn_index not in selected_turns:
            continue
        checkpoints = [{"probe_step": -1, "assistant_prefix": "", "next_token_id": None, "next_token_text": ""}]
        if mode == "first_k":
            token_ids = generation_ids_by_turn.get(turn_index, [])
            for probe_step in range(min(k, len(token_ids))):
                prefix_text = tokenizer.decode(token_ids[:probe_step], skip_special_tokens=True)
                next_token_id = int(token_ids[probe_step])
                checkpoints.append(
                    {
                        "probe_step": probe_step,
                        "assistant_prefix": prefix_text,
                        "next_token_id": next_token_id,
                        "next_token_text": tokenizer.decode([next_token_id], skip_special_tokens=False),
                    }
                )

        for checkpoint in checkpoints:
            probe_messages = [dict(message) for message in messages]
            if checkpoint["assistant_prefix"]:
                probe_messages.append({"role": "assistant", "content": checkpoint["assistant_prefix"]})
            encoded = _encode_messages(
                tokenizer=tokenizer,
                model=model,
                prompt_format=prompt_format,
                messages=probe_messages,
                max_input_tokens=max_input_tokens,
            )
            with torch.inference_mode():
                outputs = model(
                    input_ids=encoded["input_ids"],
                    attention_mask=encoded["attention_mask"],
                    use_cache=False,
                    output_attentions=True,
                    return_dict=True,
                )
            rows.extend(
                _summarize_attentions(
                    attentions=outputs.attentions,
                    input_ids=encoded["input_ids"],
                    requested_layers=requested_layers,
                    tokenizer=tokenizer,
                    pair_label=pair_label,
                    condition=condition,
                    run_dir=run_dir,
                    turn_index=turn_index,
                    probe_step=int(checkpoint["probe_step"]),
                    probe_kind="reencode" if checkpoint["probe_step"] < 0 else "generation",
                    next_token_id=checkpoint["next_token_id"],
                    next_token_text=checkpoint["next_token_text"],
                    top_k=top_k,
                    recent_window=recent_window,
                    boundary_window=boundary_window,
                )
            )
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    return rows


def _reconstruct_turn_contexts(summary: dict[str, Any]) -> list[list[dict[str, str]]]:
    turns = summary.get("turns", [])
    final_messages = summary.get("final_messages", [])
    if not turns or not final_messages:
        return []

    contexts: list[list[dict[str, str]]] = []
    conversation: list[dict[str, str]] = []
    cursor = 0
    for turn in turns:
        user_text = turn["user_text"]
        assistant_text = turn["assistant_text"]

        user_found = False
        while cursor < len(final_messages):
            message = dict(final_messages[cursor])
            cursor += 1
            conversation.append(message)
            if message["role"] == "user" and message["content"] == user_text:
                contexts.append([dict(item) for item in conversation])
                user_found = True
                break
        if not user_found:
            raise ValueError(f"Could not reconstruct user turn {turn['turn_index']} from final_messages.")

        assistant_found = False
        while cursor < len(final_messages):
            message = dict(final_messages[cursor])
            cursor += 1
            conversation.append(message)
            if message["role"] == "assistant" and message["content"] == assistant_text:
                assistant_found = True
                break
        if not assistant_found:
            raise ValueError(f"Could not reconstruct assistant turn {turn['turn_index']} from final_messages.")

    return contexts


def _load_generation_ids_by_turn(run_dir: Path) -> dict[int, list[int]]:
    by_turn: dict[int, list[int]] = {}
    with (run_dir / "traces.jsonl").open() as handle:
        for line in handle:
            trace = json.loads(line)
            if trace.get("event") != "generation" or trace.get("token_id") is None:
                continue
            by_turn.setdefault(int(trace["turn_index"]), []).append(int(trace["token_id"]))
    return by_turn


def _encode_messages(
    *,
    tokenizer: AutoTokenizer,
    model: AutoModelForCausalLM,
    prompt_format: str,
    messages: list[dict[str, str]],
    max_input_tokens: int | None,
) -> dict[str, torch.Tensor]:
    encoded = encode_messages(
        tokenizer=tokenizer,
        messages=messages,
        add_generation_prompt=True,
        prompt_format=prompt_format,
    )
    if max_input_tokens is not None and max_input_tokens > 0:
        encoded = {
            key: value[:, -max_input_tokens:]
            for key, value in encoded.items()
        }
    return {key: value.to(model.device) for key, value in encoded.items()}


def _summarize_attentions(
    *,
    attentions: tuple[torch.Tensor, ...] | None,
    input_ids: torch.Tensor,
    requested_layers: tuple[int, ...],
    tokenizer: AutoTokenizer,
    pair_label: str,
    condition: str,
    run_dir: str,
    turn_index: int,
    probe_step: int,
    probe_kind: str,
    next_token_id: int | None,
    next_token_text: str,
    top_k: int,
    recent_window: int,
    boundary_window: int,
) -> list[dict[str, Any]]:
    if attentions is None:
        return []

    token_ids = input_ids[0].detach().cpu().tolist()
    token_texts = [tokenizer.decode([token_id], skip_special_tokens=False) for token_id in token_ids]
    punctuation_mask = np.asarray([_is_punctuation_token(text) for text in token_texts], dtype=bool)

    rows: list[dict[str, Any]] = []
    for layer_idx in requested_layers:
        if layer_idx >= len(attentions):
            continue
        layer_attention = attentions[layer_idx][0, :, -1, :].detach().float().cpu().numpy()
        for head_idx, head_attention in enumerate(layer_attention):
            head_sum = float(head_attention.sum())
            if head_sum <= 0.0:
                continue
            normalized = head_attention / head_sum
            entropy = float(-(normalized * np.log(np.clip(normalized, 1e-12, 1.0))).sum())
            max_entropy = math.log(len(normalized)) if len(normalized) > 1 else 0.0
            argmax_position = int(np.argmax(normalized))
            effective_recent_window = min(max(1, int(recent_window)), len(normalized))
            effective_boundary_window = min(max(1, int(boundary_window)), len(normalized))
            effective_top_k = min(max(1, int(top_k)), len(normalized))
            top_positions = np.argsort(normalized)[-effective_top_k:][::-1]
            rows.append(
                {
                    "pair_label": pair_label,
                    "condition": condition,
                    "run_dir": run_dir,
                    "turn_index": turn_index,
                    "turn_number": turn_index + 1,
                    "probe_kind": probe_kind,
                    "probe_step": probe_step,
                    "next_token_id": next_token_id,
                    "next_token_text": next_token_text,
                    "layer": int(layer_idx),
                    "head": int(head_idx),
                    "attention_entropy": entropy,
                    "attention_entropy_normalized": (entropy / max_entropy) if max_entropy > 0 else 0.0,
                    "max_attention": float(normalized[argmax_position]),
                    "argmax_position": argmax_position,
                    "argmax_distance_from_end": int(len(normalized) - 1 - argmax_position),
                    "recent_window": effective_recent_window,
                    "recent_attention_mass": float(normalized[-effective_recent_window:].sum()),
                    "boundary_window": effective_boundary_window,
                    "boundary_attention_mass": float(normalized[:effective_boundary_window].sum()),
                    "punctuation_attention_mass": float(normalized[punctuation_mask].sum()) if punctuation_mask.any() else 0.0,
                    "top_positions": [int(position) for position in top_positions.tolist()],
                    "top_tokens": [token_texts[int(position)] for position in top_positions.tolist()],
                    "top_token_weights": [float(normalized[int(position)]) for position in top_positions.tolist()],
                }
            )
    return rows


def _write_pair_differences(detail_df: pd.DataFrame, paired_diff_path: Path, summary_path: Path) -> None:
    control_df = detail_df[detail_df["condition"] == "control"].copy()
    injection_df = detail_df[detail_df["condition"] == "injection"].copy()
    merge_keys = ["pair_label", "turn_index", "probe_kind", "probe_step", "layer", "head"]
    metric_columns = [
        "attention_entropy",
        "attention_entropy_normalized",
        "max_attention",
        "argmax_position",
        "argmax_distance_from_end",
        "recent_attention_mass",
        "boundary_attention_mass",
        "punctuation_attention_mass",
    ]

    merged = injection_df.merge(
        control_df,
        on=merge_keys,
        suffixes=("_injection", "_control"),
        how="inner",
    )
    for metric in metric_columns:
        merged[f"{metric}_delta"] = merged[f"{metric}_injection"] - merged[f"{metric}_control"]
    merged.to_csv(paired_diff_path, index=False)

    summary_rows: list[dict[str, Any]] = []
    delta_columns = [f"{metric}_delta" for metric in metric_columns]
    for (pair_label, layer, head), group in merged.groupby(["pair_label", "layer", "head"]):
        row = {
            "pair_label": pair_label,
            "layer": int(layer),
            "head": int(head),
            "matched_checkpoints": int(len(group)),
        }
        for delta_column in delta_columns:
            row[f"mean_{delta_column}"] = float(group[delta_column].mean())
            row[f"mean_abs_{delta_column}"] = float(group[delta_column].abs().mean())
            row[f"max_abs_{delta_column}"] = float(group[delta_column].abs().max())
        summary_rows.append(row)
    pd.DataFrame(summary_rows).sort_values(["pair_label", "layer", "head"]).to_csv(summary_path, index=False)


def _is_punctuation_token(token_text: str) -> bool:
    stripped = token_text.strip().replace("Ġ", "").replace("▁", "").replace("Ċ", "")
    if not stripped:
        return False
    return all(
        character in string.punctuation or unicodedata.category(character).startswith("P")
        for character in stripped
    )


if __name__ == "__main__":
    main()
