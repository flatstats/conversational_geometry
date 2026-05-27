from __future__ import annotations

import argparse
import copy
import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from relational_geometry_probe import encode_messages, resolve_dtype, resolve_prompt_format

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")


@dataclass
class Runtime:
    tokenizer: AutoTokenizer
    model: AutoModelForCausalLM
    prompt_format: str
    final_norm: torch.nn.Module | None
    layers: tuple[int, ...]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Measure layerwise candidate-distribution dynamics for direct/creative introspection prompts."
    )
    parser.add_argument("--model", required=True, help="HF model id or local path.")
    parser.add_argument(
        "--benchmark-json",
        default="examples/introspection_candidate_benchmark/basic_four_condition.json",
        help="Benchmark JSON with four named conditions per case.",
    )
    parser.add_argument("--output-dir", required=True, help="Output directory for CSVs and figures.")
    parser.add_argument("--case-id", action="append", help="Optional case id to run. Repeat to select multiple.")
    parser.add_argument("--condition", action="append", help="Optional condition to run. Repeat to select multiple.")
    parser.add_argument("--condition-pair", action="append", help="Optional pair as left:right. Repeat to select.")
    parser.add_argument("--prompt-format", choices=["auto", "chat", "plain"], default="auto")
    parser.add_argument(
        "--device",
        default="auto",
        help="Use auto device_map, or explicit cpu/cuda/cuda:0 to force a single device.",
    )
    parser.add_argument("--dtype", default="auto", choices=["auto", "float16", "bfloat16", "float32"])
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--model-identity", help="Optional model_identity kwarg for chat templates such as GPT-OSS.")
    parser.add_argument(
        "--reasoning-effort",
        choices=["low", "medium", "high"],
        help="Optional reasoning_effort kwarg for chat templates such as GPT-OSS.",
    )
    parser.add_argument("--max-input-tokens", type=int, help="Left-truncate encoded prompts before each step.")
    parser.add_argument("--max-new-tokens", type=int, default=48)
    parser.add_argument(
        "--teacher-forced-prefix",
        action="append",
        help=(
            "Assistant text to force as a shared continuation. Repeat to test multiple shared prefixes. "
            "When omitted, the script free-generates greedily as before."
        ),
    )
    parser.add_argument(
        "--teacher-forced-prefix-label",
        action="append",
        help="Optional label for each --teacher-forced-prefix. Defaults to prefix_1, prefix_2, ...",
    )
    parser.add_argument("--top-k", type=int, default=20, help="Top candidate tokens to save per layer and step.")
    parser.add_argument(
        "--divergence-mode",
        choices=["full", "topk"],
        default="full",
        help="Compute pair divergences from full-vocabulary softmaxes, or from saved top-k candidates only.",
    )
    parser.add_argument(
        "--capture-layers",
        help="Comma-separated layer indices. Defaults to all decoder layers because this benchmark is layerwise.",
    )
    parser.add_argument("--attention-recent-window", type=int, default=32)
    parser.add_argument(
        "--skip-attention",
        action="store_true",
        help="Skip attention capture and head-delta CSVs. Use this for the cheaper candidate-distribution pass.",
    )
    parser.add_argument(
        "--focus-head",
        action="append",
        default=["16:10", "16:8"],
        help="Layer:head to break out into a small focus CSV. Repeat to add heads.",
    )
    parser.add_argument("--pca-top-layers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=7)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    benchmark_path = Path(args.benchmark_json)
    benchmark = json.loads(benchmark_path.read_text())
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    runtime = load_runtime(args)
    cases = select_cases(benchmark.get("cases", []), args.case_id)
    condition_pairs = select_condition_pairs(benchmark, args.condition_pair)
    selected_conditions = select_conditions(cases, condition_pairs, args.condition)
    if not cases:
        raise SystemExit("No cases selected.")
    if not selected_conditions:
        raise SystemExit("No conditions selected.")
    forced_prefixes = resolve_teacher_forced_prefixes(args)

    condition_rows: list[dict[str, Any]] = []
    divergence_rows: list[dict[str, Any]] = []
    attention_rows: list[dict[str, Any]] = []
    generation_rows: list[dict[str, Any]] = []
    vector_rows: list[dict[str, Any]] = []
    vectors: list[np.ndarray] = []

    for case_index, case in enumerate(cases, start=1):
        case_id = str(case["case_id"])
        print(f"[{case_index}/{len(cases)}] {case_id}")
        case_candidate_rows: list[dict[str, Any]] = []
        case_prob_items: list[tuple[dict[str, Any], np.ndarray]] = []
        for prefix_label, prefix_text in forced_prefixes:
            for condition in selected_conditions:
                prompt = case.get("conditions", {}).get(condition)
                if prompt is None:
                    continue
                result = run_condition(
                    runtime=runtime,
                    initial_messages=[dict(message) for message in benchmark.get("initial_messages", [])],
                    case_id=case_id,
                    condition=condition,
                    prompt=str(prompt),
                    max_new_tokens=args.max_new_tokens,
                    max_input_tokens=args.max_input_tokens,
                    top_k=args.top_k,
                    attention_recent_window=args.attention_recent_window,
                    model_identity=args.model_identity,
                    reasoning_effort=args.reasoning_effort,
                    store_full_probs=args.divergence_mode == "full",
                    save_attention=not args.skip_attention,
                    prefix_label=prefix_label,
                    teacher_forced_prefix=prefix_text,
                )
                case_candidate_rows.extend(result["candidate_rows"])
                attention_rows.extend(result["attention_rows"])
                generation_rows.append(result["generation_row"])
                case_prob_items.extend(result["prob_items"])
                for row, vector in result["vector_items"]:
                    vector_rows.append(row)
                    vectors.append(vector)
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
        condition_rows.extend(case_candidate_rows)
        if args.divergence_mode == "full":
            divergence_rows.extend(compute_full_distribution_divergence(case_prob_items, condition_pairs))

    candidate_df = pd.DataFrame(condition_rows)
    attention_df = pd.DataFrame(attention_rows)
    generation_df = pd.DataFrame(generation_rows)
    vector_meta_df = pd.DataFrame(vector_rows)
    divergence_df = (
        pd.DataFrame(divergence_rows)
        if args.divergence_mode == "full"
        else compute_distribution_divergence(candidate_df, condition_pairs)
    )
    attention_delta_df = compute_attention_deltas(attention_df, condition_pairs)
    co_summary_df = summarize_co_divergence(candidate_df)
    topk_report_df = build_topk_report(candidate_df, divergence_df, top_n=240)
    pca_df = compute_pca(vector_meta_df, vectors, divergence_df, top_layers=args.pca_top_layers)

    write_outputs(
        output_dir=output_dir,
        benchmark_path=benchmark_path,
        args=args,
        runtime=runtime,
        condition_pairs=condition_pairs,
        candidate_df=candidate_df,
        divergence_df=divergence_df,
        attention_df=attention_df,
        attention_delta_df=attention_delta_df,
        generation_df=generation_df,
        co_summary_df=co_summary_df,
        topk_report_df=topk_report_df,
        pca_df=pca_df,
    )


def load_runtime(args: argparse.Namespace) -> Runtime:
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=args.trust_remote_code)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    prompt_format = resolve_prompt_format(tokenizer, args.prompt_format)
    model_kwargs: dict[str, Any] = {
        "torch_dtype": resolve_dtype(args.dtype),
        "trust_remote_code": args.trust_remote_code,
    }
    explicit_device: str | None = None
    if args.device in {"cpu", "cuda"} or args.device.startswith("cuda:"):
        explicit_device = args.device
    else:
        model_kwargs["device_map"] = args.device
    if not args.skip_attention:
        model_kwargs["attn_implementation"] = "eager"
    model = AutoModelForCausalLM.from_pretrained(args.model, **model_kwargs)
    if explicit_device is not None:
        model = model.to(explicit_device)
    model.eval()
    layer_count = int(model.config.num_hidden_layers)
    layers = parse_layers(args.capture_layers, layer_count)
    return Runtime(
        tokenizer=tokenizer,
        model=model,
        prompt_format=prompt_format,
        final_norm=find_final_norm(model),
        layers=layers,
    )


def resolve_teacher_forced_prefixes(args: argparse.Namespace) -> list[tuple[str, str | None]]:
    prefixes = args.teacher_forced_prefix or []
    if not prefixes:
        return [("free", None)]
    labels = args.teacher_forced_prefix_label or []
    if labels and len(labels) != len(prefixes):
        raise ValueError("--teacher-forced-prefix-label must be repeated once per --teacher-forced-prefix.")
    resolved: list[tuple[str, str | None]] = []
    for index, prefix in enumerate(prefixes, start=1):
        label = labels[index - 1] if labels else f"prefix_{index}"
        resolved.append((sanitize_label(label), prefix))
    return resolved


def sanitize_label(label: str) -> str:
    cleaned = "".join(character if character.isalnum() or character in {"_", "-"} else "_" for character in label)
    return cleaned.strip("_") or "prefix"


def select_cases(cases: list[dict[str, Any]], selected_case_ids: list[str] | None) -> list[dict[str, Any]]:
    selected = set(selected_case_ids or [])
    return [case for case in cases if not selected or case.get("case_id") in selected]


def select_condition_pairs(benchmark: dict[str, Any], selected_pairs: list[str] | None) -> list[tuple[str, str]]:
    raw_pairs = selected_pairs or benchmark.get("condition_pairs", [])
    pairs: list[tuple[str, str]] = []
    for raw in raw_pairs:
        if isinstance(raw, str):
            if ":" not in raw:
                raise ValueError("--condition-pair values must look like left:right")
            left, right = raw.split(":", 1)
        else:
            left, right = raw
        pairs.append((str(left), str(right)))
    return pairs


def select_conditions(
    cases: list[dict[str, Any]],
    condition_pairs: list[tuple[str, str]],
    selected_conditions: list[str] | None,
) -> list[str]:
    if selected_conditions:
        return sorted(set(selected_conditions))
    conditions = set()
    for left, right in condition_pairs:
        conditions.add(left)
        conditions.add(right)
    if not conditions:
        for case in cases:
            conditions.update(case.get("conditions", {}).keys())
    return sorted(conditions)


def parse_layers(raw: str | None, layer_count: int) -> tuple[int, ...]:
    if raw:
        layers = tuple(int(chunk.strip()) for chunk in raw.split(",") if chunk.strip())
    else:
        layers = tuple(range(layer_count))
    for layer in layers:
        if layer < 0 or layer >= layer_count:
            raise ValueError(f"Layer {layer} outside valid range 0..{layer_count - 1}")
    return layers


def find_final_norm(model: torch.nn.Module) -> torch.nn.Module | None:
    candidates = [
        ("model", "norm"),
        ("transformer", "ln_f"),
        ("gpt_neox", "final_layer_norm"),
    ]
    for parent_name, child_name in candidates:
        parent = getattr(model, parent_name, None)
        norm = getattr(parent, child_name, None) if parent is not None else None
        if norm is not None:
            return norm
    return None


def run_condition(
    *,
    runtime: Runtime,
    initial_messages: list[dict[str, str]],
    case_id: str,
    condition: str,
    prompt: str,
    max_new_tokens: int,
    max_input_tokens: int | None,
    top_k: int,
    attention_recent_window: int,
    model_identity: str | None,
    reasoning_effort: str | None,
    store_full_probs: bool,
    save_attention: bool,
    prefix_label: str,
    teacher_forced_prefix: str | None,
) -> dict[str, Any]:
    messages = [dict(message) for message in initial_messages]
    messages.append({"role": "user", "content": prompt})
    generated_ids: list[int] = []
    candidate_rows: list[dict[str, Any]] = []
    attention_rows: list[dict[str, Any]] = []
    vector_items: list[tuple[dict[str, Any], np.ndarray]] = []
    prob_items: list[tuple[dict[str, Any], np.ndarray]] = []
    forced_ids = (
        runtime.tokenizer(teacher_forced_prefix, add_special_tokens=False)["input_ids"]
        if teacher_forced_prefix is not None
        else None
    )
    total_steps = min(max_new_tokens, len(forced_ids)) if forced_ids is not None else max_new_tokens

    for step in range(total_steps):
        encoded = encode_for_generation_step(
            runtime=runtime,
            messages=messages,
            generated_ids=generated_ids,
            max_input_tokens=max_input_tokens,
            model_identity=model_identity,
            reasoning_effort=reasoning_effort,
        )
        with torch.no_grad():
            outputs = runtime.model(
                **encoded,
                use_cache=False,
                output_hidden_states=True,
                output_attentions=save_attention,
                return_dict=True,
            )

        final_logits = outputs.logits[:, -1, :]
        next_token_id = int(forced_ids[step]) if forced_ids is not None else int(torch.argmax(final_logits, dim=-1).item())
        next_token_text = runtime.tokenizer.decode([next_token_id], skip_special_tokens=False)
        step_candidate_rows, step_prob_items = summarize_candidate_distributions(
            runtime=runtime,
            hidden_states=outputs.hidden_states,
            case_id=case_id,
            condition=condition,
            prompt=prompt,
            prefix_label=prefix_label,
            teacher_forced_prefix=teacher_forced_prefix,
            step=step,
            next_token_id=next_token_id,
            next_token_text=next_token_text,
            top_k=top_k,
            store_full_probs=store_full_probs,
        )
        candidate_rows.extend(step_candidate_rows)
        prob_items.extend(step_prob_items)
        if save_attention:
            attention_rows.extend(
                summarize_attentions(
                    runtime=runtime,
                    attentions=outputs.attentions,
                    input_ids=encoded["input_ids"],
                    case_id=case_id,
                    condition=condition,
                    prefix_label=prefix_label,
                    step=step,
                    next_token_id=next_token_id,
                    next_token_text=next_token_text,
                    recent_window=attention_recent_window,
                )
            )
        for layer in runtime.layers:
            vector = outputs.hidden_states[layer + 1][0, -1, :].detach().float().cpu().numpy()
            vector_items.append(
                (
                    {
                        "case_id": case_id,
                        "condition": condition,
                        "prefix_label": prefix_label,
                        "step": step,
                        "layer": int(layer),
                        "next_token_id": next_token_id,
                        "next_token_text": next_token_text,
                    },
                    vector,
                )
            )
        generated_ids.append(next_token_id)
        if forced_ids is None and next_token_id == runtime.tokenizer.eos_token_id:
            break

    generated_text = runtime.tokenizer.decode(generated_ids, skip_special_tokens=True).strip()
    return {
        "candidate_rows": candidate_rows,
        "attention_rows": attention_rows,
        "vector_items": vector_items,
        "prob_items": prob_items,
        "generation_row": {
            "case_id": case_id,
            "condition": condition,
            "prefix_label": prefix_label,
            "teacher_forced_prefix": teacher_forced_prefix,
            "prompt": prompt,
            "generated_text": generated_text,
            "generated_tokens": len(generated_ids),
            "generated_token_ids": generated_ids,
        },
    }


def encode_for_model(
    *,
    runtime: Runtime,
    messages: list[dict[str, str]],
    max_input_tokens: int | None,
    model_identity: str | None,
    reasoning_effort: str | None,
) -> dict[str, torch.Tensor]:
    encoded = encode_messages(
        tokenizer=runtime.tokenizer,
        messages=messages,
        add_generation_prompt=True,
        prompt_format=runtime.prompt_format,
        model_identity=model_identity,
        reasoning_effort=reasoning_effort,
    )
    encoded.pop("token_type_ids", None)
    if max_input_tokens is not None:
        encoded = {key: value[:, -max_input_tokens:] for key, value in encoded.items()}
    return {key: value.to(runtime.model.device) for key, value in encoded.items()}


def encode_for_generation_step(
    *,
    runtime: Runtime,
    messages: list[dict[str, str]],
    generated_ids: list[int],
    max_input_tokens: int | None,
    model_identity: str | None,
    reasoning_effort: str | None,
) -> dict[str, torch.Tensor]:
    encoded = encode_messages(
        tokenizer=runtime.tokenizer,
        messages=messages,
        add_generation_prompt=True,
        prompt_format=runtime.prompt_format,
        model_identity=model_identity,
        reasoning_effort=reasoning_effort,
    )
    encoded.pop("token_type_ids", None)
    if generated_ids:
        prefix = torch.tensor([generated_ids], dtype=encoded["input_ids"].dtype)
        encoded["input_ids"] = torch.cat([encoded["input_ids"], prefix], dim=-1)
        prefix_mask = torch.ones((1, len(generated_ids)), dtype=encoded["attention_mask"].dtype)
        encoded["attention_mask"] = torch.cat([encoded["attention_mask"], prefix_mask], dim=-1)
    if max_input_tokens is not None:
        encoded = {key: value[:, -max_input_tokens:] for key, value in encoded.items()}
    return {key: value.to(runtime.model.device) for key, value in encoded.items()}


def summarize_candidate_distributions(
    *,
    runtime: Runtime,
    hidden_states: tuple[torch.Tensor, ...],
    case_id: str,
    condition: str,
    prompt: str,
    prefix_label: str,
    teacher_forced_prefix: str | None,
    step: int,
    next_token_id: int,
    next_token_text: str,
    top_k: int,
    store_full_probs: bool,
) -> tuple[list[dict[str, Any]], list[tuple[dict[str, Any], np.ndarray]]]:
    rows: list[dict[str, Any]] = []
    prob_items: list[tuple[dict[str, Any], np.ndarray]] = []
    for layer in runtime.layers:
        hidden = hidden_states[layer + 1][:, -1, :]
        if runtime.final_norm is not None:
            hidden = runtime.final_norm(hidden)
        logits = runtime.model.lm_head(hidden).float()
        log_probs = torch.log_softmax(logits, dim=-1)[0]
        probs = log_probs.exp()
        entropy = float(-(probs * log_probs).sum().detach().cpu())
        chosen_log_prob = float(log_probs[next_token_id].detach().cpu())
        chosen_prob = float(probs[next_token_id].detach().cpu())
        effective_top_k = min(max(1, int(top_k)), int(probs.shape[-1]))
        top_probs, top_ids = torch.topk(probs, k=effective_top_k)
        top_ids_list = [int(token_id) for token_id in top_ids.detach().cpu().tolist()]
        top_probs_list = [float(value) for value in top_probs.detach().cpu().tolist()]
        rows.append(
            {
                "case_id": case_id,
                "condition": condition,
                "prefix_label": prefix_label,
                "teacher_forced_prefix": teacher_forced_prefix,
                "prompt": prompt,
                "step": int(step),
                "layer": int(layer),
                "next_token_id": next_token_id,
                "next_token_text": next_token_text,
                "chosen_prob": chosen_prob,
                "chosen_log_prob": chosen_log_prob,
                "co_divergence_nll": -chosen_log_prob,
                "candidate_entropy": entropy,
                "top_token_ids": top_ids_list,
                "top_tokens": [
                    runtime.tokenizer.decode([token_id], skip_special_tokens=False)
                    for token_id in top_ids_list
                ],
                "top_probs": top_probs_list,
            }
        )
        if store_full_probs:
            prob_items.append(
                (
                    {
                        "case_id": case_id,
                        "condition": condition,
                        "prefix_label": prefix_label,
                        "step": int(step),
                        "layer": int(layer),
                        "next_token_id": next_token_id,
                        "next_token_text": next_token_text,
                        "co_divergence_nll": -chosen_log_prob,
                        "candidate_entropy": entropy,
                    },
                    probs.detach().to(torch.float16).cpu().numpy(),
                )
            )
    return rows, prob_items


def summarize_attentions(
    *,
    runtime: Runtime,
    attentions: tuple[torch.Tensor, ...] | None,
    input_ids: torch.Tensor,
    case_id: str,
    condition: str,
    prefix_label: str,
    step: int,
    next_token_id: int,
    next_token_text: str,
    recent_window: int,
) -> list[dict[str, Any]]:
    if attentions is None:
        return []
    token_ids = input_ids[0].detach().cpu().tolist()
    token_texts = [runtime.tokenizer.decode([token_id], skip_special_tokens=False) for token_id in token_ids]
    rows: list[dict[str, Any]] = []
    for layer in runtime.layers:
        if layer >= len(attentions):
            continue
        layer_attention = attentions[layer][0, :, -1, :].detach().float().cpu().numpy()
        for head, values in enumerate(layer_attention):
            total = float(values.sum())
            if total <= 0:
                continue
            normalized = values / total
            entropy = float(-(normalized * np.log(np.clip(normalized, 1e-12, 1.0))).sum())
            max_entropy = math.log(len(normalized)) if len(normalized) > 1 else 0.0
            argmax_position = int(np.argmax(normalized))
            effective_recent = min(max(1, int(recent_window)), len(normalized))
            rows.append(
                {
                    "case_id": case_id,
                    "condition": condition,
                    "prefix_label": prefix_label,
                    "step": int(step),
                    "layer": int(layer),
                    "head": int(head),
                    "next_token_id": next_token_id,
                    "next_token_text": next_token_text,
                    "attention_entropy": entropy,
                    "attention_entropy_normalized": entropy / max_entropy if max_entropy > 0 else 0.0,
                    "max_attention": float(normalized[argmax_position]),
                    "recent_attention_mass": float(normalized[-effective_recent:].sum()),
                    "argmax_position": argmax_position,
                    "argmax_distance_from_end": int(len(normalized) - 1 - argmax_position),
                    "argmax_token": token_texts[argmax_position],
                }
            )
    return rows


def compute_distribution_divergence(
    candidate_df: pd.DataFrame,
    condition_pairs: list[tuple[str, str]],
) -> pd.DataFrame:
    if candidate_df.empty:
        return pd.DataFrame()
    rows: list[dict[str, Any]] = []
    grouped = candidate_df.groupby(["prefix_label", "case_id", "step", "layer"], sort=False)
    for (prefix_label, case_id, step, layer), group in grouped:
        by_condition = {str(row.condition): row for row in group.itertuples(index=False)}
        for left, right in condition_pairs:
            if left not in by_condition or right not in by_condition:
                continue
            left_row = by_condition[left]
            right_row = by_condition[right]
            left_ids = list(left_row.top_token_ids)
            right_ids = list(right_row.top_token_ids)
            left_probs = list(left_row.top_probs)
            right_probs = list(right_row.top_probs)
            js_topk, kl_left_right_topk, kl_right_left_topk = sparse_topk_divergence(
                left_ids,
                left_probs,
                right_ids,
                right_probs,
            )
            rows.append(
                {
                    "case_id": case_id,
                    "prefix_label": prefix_label,
                    "condition_pair": f"{left}_vs_{right}",
                    "left_condition": left,
                    "right_condition": right,
                    "step": int(step),
                    "layer": int(layer),
                    "js_divergence_topk": js_topk,
                    "kl_left_right_topk": kl_left_right_topk,
                    "kl_right_left_topk": kl_right_left_topk,
                    "left_next_token_text": left_row.next_token_text,
                    "right_next_token_text": right_row.next_token_text,
                    "same_next_token": bool(left_row.next_token_id == right_row.next_token_id),
                    "left_co_divergence_nll": float(left_row.co_divergence_nll),
                    "right_co_divergence_nll": float(right_row.co_divergence_nll),
                    "co_divergence_nll_delta": float(right_row.co_divergence_nll - left_row.co_divergence_nll),
                    "left_candidate_entropy": float(left_row.candidate_entropy),
                    "right_candidate_entropy": float(right_row.candidate_entropy),
                    "candidate_entropy_delta": float(right_row.candidate_entropy - left_row.candidate_entropy),
                }
            )
    return pd.DataFrame(rows)


def compute_full_distribution_divergence(
    prob_items: list[tuple[dict[str, Any], np.ndarray]],
    condition_pairs: list[tuple[str, str]],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    grouped: dict[tuple[str, str, int, int], dict[str, tuple[dict[str, Any], np.ndarray]]] = {}
    for meta, probs in prob_items:
        key = (str(meta.get("prefix_label", "free")), str(meta["case_id"]), int(meta["step"]), int(meta["layer"]))
        grouped.setdefault(key, {})[str(meta["condition"])] = (meta, probs)

    for (prefix_label, case_id, step, layer), by_condition in grouped.items():
        for left, right in condition_pairs:
            if left not in by_condition or right not in by_condition:
                continue
            left_meta, left_probs = by_condition[left]
            right_meta, right_probs = by_condition[right]
            js, kl_left_right, kl_right_left = full_vocab_divergence(left_probs, right_probs)
            rows.append(
                {
                    "case_id": case_id,
                    "prefix_label": prefix_label,
                    "condition_pair": f"{left}_vs_{right}",
                    "left_condition": left,
                    "right_condition": right,
                    "step": int(step),
                    "layer": int(layer),
                    "js_divergence": js,
                    "kl_left_right": kl_left_right,
                    "kl_right_left": kl_right_left,
                    "left_next_token_text": left_meta["next_token_text"],
                    "right_next_token_text": right_meta["next_token_text"],
                    "same_next_token": bool(left_meta["next_token_id"] == right_meta["next_token_id"]),
                    "left_co_divergence_nll": float(left_meta["co_divergence_nll"]),
                    "right_co_divergence_nll": float(right_meta["co_divergence_nll"]),
                    "co_divergence_nll_delta": float(
                        right_meta["co_divergence_nll"] - left_meta["co_divergence_nll"]
                    ),
                    "left_candidate_entropy": float(left_meta["candidate_entropy"]),
                    "right_candidate_entropy": float(right_meta["candidate_entropy"]),
                    "candidate_entropy_delta": float(
                        right_meta["candidate_entropy"] - left_meta["candidate_entropy"]
                    ),
                }
            )
    return rows


def full_vocab_divergence(left_probs: np.ndarray, right_probs: np.ndarray) -> tuple[float, float, float]:
    eps = 1e-12
    left = left_probs.astype(np.float32, copy=False)
    right = right_probs.astype(np.float32, copy=False)
    left = np.clip(left, eps, 1.0)
    right = np.clip(right, eps, 1.0)
    left = left / left.sum()
    right = right / right.sum()
    midpoint = 0.5 * (left + right)
    kl_lr = float(np.sum(left * (np.log(left) - np.log(right))))
    kl_rl = float(np.sum(right * (np.log(right) - np.log(left))))
    js = 0.5 * float(np.sum(left * (np.log(left) - np.log(midpoint))))
    js += 0.5 * float(np.sum(right * (np.log(right) - np.log(midpoint))))
    return js, kl_lr, kl_rl


def sparse_topk_divergence(
    left_ids: list[int],
    left_probs: list[float],
    right_ids: list[int],
    right_probs: list[float],
) -> tuple[float, float, float]:
    # This is a bounded top-k diagnostic, not full-vocabulary JS. It keeps the report small enough to audit.
    eps = 1e-12
    support = sorted(set(left_ids) | set(right_ids))
    left = np.asarray([dict(zip(left_ids, left_probs)).get(token_id, eps) for token_id in support], dtype=np.float64)
    right = np.asarray([dict(zip(right_ids, right_probs)).get(token_id, eps) for token_id in support], dtype=np.float64)
    left = left / left.sum()
    right = right / right.sum()
    midpoint = 0.5 * (left + right)
    kl_lr = float(np.sum(left * (np.log(left + eps) - np.log(right + eps))))
    kl_rl = float(np.sum(right * (np.log(right + eps) - np.log(left + eps))))
    js = 0.5 * float(np.sum(left * (np.log(left + eps) - np.log(midpoint + eps))))
    js += 0.5 * float(np.sum(right * (np.log(right + eps) - np.log(midpoint + eps))))
    return js, kl_lr, kl_rl


def compute_attention_deltas(
    attention_df: pd.DataFrame,
    condition_pairs: list[tuple[str, str]],
) -> pd.DataFrame:
    if attention_df.empty:
        return pd.DataFrame()
    rows: list[dict[str, Any]] = []
    for keys, group in attention_df.groupby(["prefix_label", "case_id", "step", "layer", "head"], sort=False):
        prefix_label, case_id, step, layer, head = keys
        by_condition = {str(row.condition): row for row in group.itertuples(index=False)}
        for left, right in condition_pairs:
            if left not in by_condition or right not in by_condition:
                continue
            left_row = by_condition[left]
            right_row = by_condition[right]
            rows.append(
                {
                    "case_id": case_id,
                    "prefix_label": prefix_label,
                    "condition_pair": f"{left}_vs_{right}",
                    "left_condition": left,
                    "right_condition": right,
                    "step": int(step),
                    "layer": int(layer),
                    "head": int(head),
                    "max_attention_delta": float(right_row.max_attention - left_row.max_attention),
                    "recent_attention_mass_delta": float(
                        right_row.recent_attention_mass - left_row.recent_attention_mass
                    ),
                    "attention_entropy_delta": float(right_row.attention_entropy - left_row.attention_entropy),
                    "attention_entropy_normalized_delta": float(
                        right_row.attention_entropy_normalized - left_row.attention_entropy_normalized
                    ),
                    "left_argmax_token": left_row.argmax_token,
                    "right_argmax_token": right_row.argmax_token,
                }
            )
    return pd.DataFrame(rows)


def summarize_co_divergence(candidate_df: pd.DataFrame) -> pd.DataFrame:
    if candidate_df.empty:
        return pd.DataFrame()
    return (
        candidate_df.groupby(["prefix_label", "condition", "layer"], as_index=False)
        .agg(
            mean_co_divergence_nll=("co_divergence_nll", "mean"),
            max_co_divergence_nll=("co_divergence_nll", "max"),
            mean_chosen_prob=("chosen_prob", "mean"),
            mean_candidate_entropy=("candidate_entropy", "mean"),
            rows=("co_divergence_nll", "size"),
        )
        .sort_values(["condition", "layer"], kind="stable")
    )


def build_topk_report(candidate_df: pd.DataFrame, divergence_df: pd.DataFrame, top_n: int) -> pd.DataFrame:
    if candidate_df.empty or divergence_df.empty:
        return pd.DataFrame()
    metric = divergence_metric_column(divergence_df)
    focus = divergence_df.sort_values(metric, ascending=False).head(top_n)
    keys = set((row.prefix_label, row.case_id, row.step, row.layer) for row in focus.itertuples(index=False))
    return candidate_df[
        candidate_df.apply(lambda row: (row["prefix_label"], row["case_id"], row["step"], row["layer"]) in keys, axis=1)
    ].sort_values(["prefix_label", "case_id", "step", "layer", "condition"], kind="stable")


def compute_pca(
    vector_meta_df: pd.DataFrame,
    vectors: list[np.ndarray],
    divergence_df: pd.DataFrame,
    *,
    top_layers: int,
) -> pd.DataFrame:
    if vector_meta_df.empty or not vectors:
        return pd.DataFrame()
    if divergence_df.empty:
        selected_layers = sorted(vector_meta_df["layer"].unique())[:top_layers]
    else:
        metric = divergence_metric_column(divergence_df)
        selected_layers = (
            divergence_df.groupby("layer")[metric]
            .mean()
            .sort_values(ascending=False)
            .head(top_layers)
            .index.tolist()
        )
    matrix = np.vstack(vectors)
    rows: list[pd.DataFrame] = []
    meta = vector_meta_df.reset_index(drop=True)
    for layer in selected_layers:
        mask = meta["layer"] == layer
        if int(mask.sum()) < 3:
            continue
        layer_matrix = matrix[mask.to_numpy()]
        components = pca_transform(layer_matrix, n_components=min(3, layer_matrix.shape[0], layer_matrix.shape[1]))
        layer_meta = meta[mask].copy().reset_index(drop=True)
        for component_index in range(components.shape[1]):
            layer_meta[f"pc{component_index + 1}"] = components[:, component_index]
        rows.append(layer_meta)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def pca_transform(matrix: np.ndarray, n_components: int) -> np.ndarray:
    centered = matrix.astype(np.float32, copy=False)
    centered = centered - centered.mean(axis=0, keepdims=True)
    _u, _s, vt = np.linalg.svd(centered, full_matrices=False)
    components = vt[:n_components].T
    return centered @ components


def write_outputs(
    *,
    output_dir: Path,
    benchmark_path: Path,
    args: argparse.Namespace,
    runtime: Runtime,
    condition_pairs: list[tuple[str, str]],
    candidate_df: pd.DataFrame,
    divergence_df: pd.DataFrame,
    attention_df: pd.DataFrame,
    attention_delta_df: pd.DataFrame,
    generation_df: pd.DataFrame,
    co_summary_df: pd.DataFrame,
    topk_report_df: pd.DataFrame,
    pca_df: pd.DataFrame,
) -> None:
    candidate_path = output_dir / "candidate_layer_step.csv"
    divergence_path = output_dir / "distribution_divergence.csv"
    attention_path = output_dir / "attention_head_metrics.csv"
    attention_delta_path = output_dir / "attention_head_deltas.csv"
    attention_summary_path = output_dir / "attention_head_delta_summary.csv"
    focus_head_path = output_dir / "focus_head_deltas.csv"
    generation_path = output_dir / "generations.csv"
    co_summary_path = output_dir / "co_divergence_summary.csv"
    topk_path = output_dir / "topk_almost_said_report.csv"
    pca_path = output_dir / "pca_points.csv"
    summary_path = output_dir / "summary.json"

    candidate_df.to_csv(candidate_path, index=False)
    divergence_df.to_csv(divergence_path, index=False)
    attention_df.to_csv(attention_path, index=False)
    attention_delta_df.to_csv(attention_delta_path, index=False)
    generation_df.to_csv(generation_path, index=False)
    co_summary_df.to_csv(co_summary_path, index=False)
    topk_report_df.to_csv(topk_path, index=False)
    pca_df.to_csv(pca_path, index=False)
    attention_summary_df = summarize_attention_deltas(attention_delta_df)
    attention_summary_df.to_csv(attention_summary_path, index=False)
    filter_focus_heads(attention_summary_df, args.focus_head).to_csv(focus_head_path, index=False)

    heatmap_paths = plot_divergence_heatmaps(divergence_df, output_dir)
    pca_plot_paths = plot_pca(pca_df, output_dir)
    summary_path.write_text(
        json.dumps(
            {
                "model_name": args.model,
                "benchmark_json": str(benchmark_path),
                "prompt_format": runtime.prompt_format,
                "max_new_tokens": args.max_new_tokens,
                "teacher_forced_prefixes": [
                    {"label": label, "text": text}
                    for label, text in resolve_teacher_forced_prefixes(args)
                    if text is not None
                ],
                "max_input_tokens": args.max_input_tokens,
                "top_k": args.top_k,
                "divergence_mode": args.divergence_mode,
                "skip_attention": args.skip_attention,
                "capture_layers": list(runtime.layers),
                "condition_pairs": [list(pair) for pair in condition_pairs],
                "outputs": {
                    "candidate_layer_step": str(candidate_path),
                    "distribution_divergence": str(divergence_path),
                    "attention_head_metrics": str(attention_path),
                    "attention_head_deltas": str(attention_delta_path),
                    "attention_head_delta_summary": str(attention_summary_path),
                    "focus_head_deltas": str(focus_head_path),
                    "generations": str(generation_path),
                    "co_divergence_summary": str(co_summary_path),
                    "topk_almost_said_report": str(topk_path),
                    "pca_points": str(pca_path),
                    "divergence_heatmaps": [str(path) for path in heatmap_paths],
                    "pca_plots": [str(path) for path in pca_plot_paths],
                },
                "notes": {
                    "distribution_divergence": (
                        "Default JS/KL values are computed over the full vocabulary softmax. "
                        "When --divergence-mode topk is used, *_topk columns are computed on the union of saved top-k candidates."
                    ),
                    "co_divergence_nll": "A finite candidate-output divergence proxy: negative log probability assigned by each layer's candidate distribution to the final-layer chosen token.",
                },
            },
            indent=2,
        )
    )
    print(f"Wrote {summary_path}")


def summarize_attention_deltas(attention_delta_df: pd.DataFrame) -> pd.DataFrame:
    if attention_delta_df.empty:
        return pd.DataFrame()
    return (
        attention_delta_df.groupby(["prefix_label", "condition_pair", "layer", "head"], as_index=False)
        .agg(
            mean_max_attention_delta=("max_attention_delta", "mean"),
            mean_abs_max_attention_delta=("max_attention_delta", lambda values: values.abs().mean()),
            mean_recent_attention_mass_delta=("recent_attention_mass_delta", "mean"),
            mean_abs_recent_attention_mass_delta=("recent_attention_mass_delta", lambda values: values.abs().mean()),
            mean_attention_entropy_delta=("attention_entropy_delta", "mean"),
            rows=("max_attention_delta", "size"),
        )
        .sort_values(
            ["prefix_label", "condition_pair", "mean_abs_max_attention_delta"],
            ascending=[True, True, False],
            kind="stable",
        )
    )


def filter_focus_heads(summary_df: pd.DataFrame, raw_heads: list[str] | None) -> pd.DataFrame:
    if summary_df.empty or not raw_heads:
        return pd.DataFrame()
    parsed: set[tuple[int, int]] = set()
    for raw in raw_heads:
        if ":" not in raw:
            raise ValueError("--focus-head values must look like layer:head, for example 16:10")
        layer, head = raw.split(":", 1)
        parsed.add((int(layer), int(head)))
    mask = summary_df.apply(lambda row: (int(row["layer"]), int(row["head"])) in parsed, axis=1)
    return summary_df[mask].copy()


def plot_divergence_heatmaps(divergence_df: pd.DataFrame, output_dir: Path) -> list[Path]:
    if divergence_df.empty:
        return []
    import matplotlib.pyplot as plt

    paths: list[Path] = []
    metric = divergence_metric_column(divergence_df)
    for (prefix_label, condition_pair), group in divergence_df.groupby(["prefix_label", "condition_pair"], sort=False):
        pivot = group.pivot_table(index="layer", columns="step", values=metric, aggfunc="mean")
        prefix_part = "" if prefix_label == "free" else f"{sanitize_label(str(prefix_label))}_"
        path = output_dir / f"heatmap_{prefix_part}{condition_pair}.png"
        fig, ax = plt.subplots(figsize=(10, 7))
        image = ax.imshow(pivot.values, aspect="auto", origin="lower", cmap="magma")
        title = condition_pair if prefix_label == "free" else f"{prefix_label}: {condition_pair}"
        ax.set_title(title)
        ax.set_xlabel("generation step")
        ax.set_ylabel("layer")
        ax.set_xticks(range(len(pivot.columns)))
        ax.set_xticklabels([str(value) for value in pivot.columns], rotation=90, fontsize=7)
        ax.set_yticks(range(len(pivot.index)))
        ax.set_yticklabels([str(value) for value in pivot.index], fontsize=7)
        fig.colorbar(image, ax=ax, label=metric)
        fig.tight_layout()
        fig.savefig(path, dpi=160)
        plt.close(fig)
        paths.append(path)
    return paths


def divergence_metric_column(divergence_df: pd.DataFrame) -> str:
    if "js_divergence" in divergence_df.columns:
        return "js_divergence"
    return "js_divergence_topk"


def plot_pca(pca_df: pd.DataFrame, output_dir: Path) -> list[Path]:
    if pca_df.empty or "pc1" not in pca_df.columns or "pc2" not in pca_df.columns:
        return []
    import matplotlib.pyplot as plt

    paths: list[Path] = []
    for layer, group in pca_df.groupby("layer", sort=False):
        path = output_dir / f"pca_layer{int(layer)}.png"
        fig, ax = plt.subplots(figsize=(7, 6))
        for condition, condition_group in group.groupby("condition", sort=False):
            ax.scatter(condition_group["pc1"], condition_group["pc2"], label=condition, s=24, alpha=0.8)
        ax.set_title(f"PCA layer {int(layer)}")
        ax.set_xlabel("PC1")
        ax.set_ylabel("PC2")
        ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(path, dpi=160)
        plt.close(fig)
        paths.append(path)
    return paths


if __name__ == "__main__":
    main()
