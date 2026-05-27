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

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")


@dataclass
class ProbeConfig:
    model_name: str
    prompt_format: str
    dtype: str
    device: str
    max_input_tokens: int | None
    add_generation_prompt: bool
    trust_remote_code: bool = False
    model_identity: str | None = None
    reasoning_effort: str | None = None
    generation_max_new_tokens: int = 96


@dataclass
class ProbeRuntime:
    tokenizer: Any
    prompt_format: str
    model: Any
    layers: list[Any]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Measure layerwise geometry for transactional vs relational paired conversations."
    )
    parser.add_argument("--model", required=True, help="HF model id, e.g. meta-llama/Llama-3.1-8B-Instruct")
    parser.add_argument(
        "--pair-json",
        default="examples/relational_geometry_benchmark/basic_pair.json",
        help="JSON file containing initial_messages and paired transactional/relational turns.",
    )
    parser.add_argument("--output-dir", required=True, help="Directory for CSV and heatmap outputs.")
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="Prompt for paired turns instead of using --pair-json turns. Initial messages still come from --pair-json.",
    )
    parser.add_argument("--num-turns", type=int, default=5, help="Number of interactive paired turns to collect.")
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
    parser.add_argument(
        "--max-input-tokens",
        type=int,
        help="Left-truncate encoded prompts to this many tokens before the forward pass.",
    )
    parser.add_argument(
        "--no-generation-prompt",
        action="store_true",
        help="Do not append the assistant generation prompt before measuring each turn.",
    )
    parser.add_argument(
        "--generation-max-new-tokens",
        type=int,
        default=96,
        help="Maximum assistant tokens to generate after each measured turn when --assistant-mode generated.",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    pair_path = Path(args.pair_json)
    payload = json.loads(pair_path.read_text())
    turns = collect_interactive_turns(args.num_turns) if args.interactive else list(payload.get("turns", []))
    if not turns:
        raise SystemExit("No paired turns found.")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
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
    result = run_probe(
        initial_messages=[dict(message) for message in payload.get("initial_messages", [])],
        turns=turns,
        config=config,
        assistant_mode=args.assistant_mode,
    )

    metrics_df = pd.DataFrame(result["metric_rows"])
    cosine_df = pd.DataFrame(result["cosine_rows"])
    generated_df = pd.DataFrame(result.get("generated_assistant_rows", []))
    fold_df = compute_fold_flattening(metrics_df)
    metrics_path = output_dir / "layer_turn_metrics.csv"
    cosine_path = output_dir / "pair_cosine.csv"
    fold_path = output_dir / "fold_flattening.csv"
    summary_path = output_dir / "summary.json"
    generated_path = output_dir / "generated_assistant_turns.csv"
    figure_path = output_dir / "relational_geometry_heatmap.png"
    metrics_df.to_csv(metrics_path, index=False)
    cosine_df.to_csv(cosine_path, index=False)
    fold_df.to_csv(fold_path, index=False)
    if not generated_df.empty:
        generated_df.to_csv(generated_path, index=False)
    summary_path.write_text(
        json.dumps(
            {
                "model_name": config.model_name,
                "pair_json": str(pair_path),
                "prompt_format": result["prompt_format"],
                "num_turns": len(turns),
                "assistant_mode": args.assistant_mode,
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
    plot_heatmap(metrics_df, figure_path)

    print(f"Wrote {metrics_path}")
    print(f"Wrote {fold_path}")
    print(f"Wrote {cosine_path}")
    if not generated_df.empty:
        print(f"Wrote {generated_path}")
    print(f"Wrote {figure_path}")
    print(f"Wrote {summary_path}")


def collect_interactive_turns(num_turns: int) -> list[dict[str, str]]:
    turns: list[dict[str, str]] = []
    print("Enter paired turns. Leave both prompts empty to stop.")
    for turn_index in range(num_turns):
        print(f"\nTurn {turn_index + 1}")
        transactional = input("transactional> ").strip()
        relational = input("relational> ").strip()
        if not transactional and not relational:
            break
        if not transactional or not relational:
            raise SystemExit("Each interactive turn needs both transactional and relational text.")
        assistant = input("fixed assistant reply, optional> ").strip()
        turn: dict[str, str] = {
            "transactional": transactional,
            "relational": relational,
        }
        if assistant:
            turn["assistant"] = assistant
        turns.append(turn)
    return turns


def resolve_dtype(dtype: str) -> Any:
    import torch

    mapping = {
        "auto": "auto",
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }
    if dtype not in mapping:
        raise ValueError(f"Unsupported dtype: {dtype}")
    return mapping[dtype]


def resolve_prompt_format(tokenizer: Any, prompt_format: str) -> str:
    if prompt_format not in {"auto", "chat", "plain"}:
        raise ValueError(f"Unsupported prompt format: {prompt_format}")
    if prompt_format == "auto":
        return "chat" if tokenizer.chat_template else "plain"
    if prompt_format == "chat" and not tokenizer.chat_template:
        raise ValueError(
            "Cannot use --prompt-format chat because tokenizer.chat_template is not set. "
            "Use --prompt-format plain for base models."
        )
    return prompt_format


def encode_messages(
    *,
    tokenizer: Any,
    messages: list[dict[str, str]],
    add_generation_prompt: bool,
    prompt_format: str,
    model_identity: str | None = None,
    reasoning_effort: str | None = None,
) -> dict[str, Any]:
    resolved_format = resolve_prompt_format(tokenizer, prompt_format)
    if resolved_format == "chat":
        template_kwargs = {}
        if model_identity is not None:
            template_kwargs["model_identity"] = model_identity
        if reasoning_effort is not None:
            template_kwargs["reasoning_effort"] = reasoning_effort
        return tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=add_generation_prompt,
            return_tensors="pt",
            return_dict=True,
            **template_kwargs,
        )

    prompt = render_plain_prompt(messages, add_generation_prompt=add_generation_prompt)
    encoded = tokenizer(prompt, return_tensors="pt")
    encoded.pop("token_type_ids", None)
    return encoded


def render_plain_prompt(messages: list[dict[str, str]], *, add_generation_prompt: bool) -> str:
    parts: list[str] = []
    for message in messages:
        role = str(message.get("role", "user")).strip().lower()
        content = str(message.get("content", ""))
        label = {
            "system": "System",
            "user": "User",
            "assistant": "Assistant",
        }.get(role, role.title() or "Message")
        parts.append(f"{label}: {content}".rstrip())
    if add_generation_prompt and (not messages or messages[-1].get("role") != "assistant"):
        parts.append("Assistant:")
    return "\n\n".join(parts)


def run_probe(
    *,
    initial_messages: list[dict[str, str]],
    turns: list[dict[str, Any]],
    config: ProbeConfig,
    assistant_mode: str,
) -> dict[str, Any]:
    runtime = load_probe_runtime(config)
    return run_probe_with_runtime(
        initial_messages=initial_messages,
        turns=turns,
        config=config,
        assistant_mode=assistant_mode,
        runtime=runtime,
    )


def load_probe_runtime(config: ProbeConfig) -> ProbeRuntime:
    global AutoModelForCausalLM, AutoTokenizer, torch

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch_dtype = resolve_dtype(config.dtype)
    tokenizer = AutoTokenizer.from_pretrained(
        config.model_name,
        trust_remote_code=config.trust_remote_code,
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    prompt_format = resolve_prompt_format(tokenizer, config.prompt_format)
    model = AutoModelForCausalLM.from_pretrained(
        config.model_name,
        torch_dtype=torch_dtype,
        device_map=config.device,
        trust_remote_code=config.trust_remote_code,
    )
    model.eval()
    layers = find_decoder_layers(model)
    if not layers:
        raise SystemExit("Could not locate decoder layers on this model.")
    return ProbeRuntime(
        tokenizer=tokenizer,
        prompt_format=prompt_format,
        model=model,
        layers=layers,
    )


def run_probe_with_runtime(
    *,
    initial_messages: list[dict[str, str]],
    turns: list[dict[str, Any]],
    config: ProbeConfig,
    assistant_mode: str,
    runtime: ProbeRuntime,
) -> dict[str, Any]:
    metric_rows: list[dict[str, Any]] = []
    generated_assistant_rows: list[dict[str, Any]] = []
    endpoint_vectors: dict[tuple[str, int, int, str], np.ndarray] = {}
    messages_by_condition = {
        "transactional": [dict(message) for message in initial_messages],
        "relational": [dict(message) for message in initial_messages],
    }

    for turn_index, turn in enumerate(turns):
        for condition in ("transactional", "relational"):
            user_text = str(turn[condition])
            messages = messages_by_condition[condition]
            messages.append({"role": "user", "content": user_text})
            rows, vectors = measure_prompt(
                model=runtime.model,
                tokenizer=runtime.tokenizer,
                layers=runtime.layers,
                messages=messages,
                condition=condition,
                turn_index=turn_index,
                prompt_format=runtime.prompt_format,
                max_input_tokens=config.max_input_tokens,
                add_generation_prompt=config.add_generation_prompt,
                model_identity=config.model_identity,
                reasoning_effort=config.reasoning_effort,
            )
            metric_rows.extend(rows)
            endpoint_vectors.update(vectors)

        if assistant_mode == "fixed" and turn.get("assistant"):
            assistant_text = str(turn["assistant"])
            for messages in messages_by_condition.values():
                messages.append({"role": "assistant", "content": assistant_text})
        elif assistant_mode == "generated":
            for condition in ("transactional", "relational"):
                messages = messages_by_condition[condition]
                assistant_text = generate_assistant_reply(
                    model=runtime.model,
                    tokenizer=runtime.tokenizer,
                    messages=messages,
                    prompt_format=runtime.prompt_format,
                    max_input_tokens=config.max_input_tokens,
                    max_new_tokens=config.generation_max_new_tokens,
                    model_identity=config.model_identity,
                    reasoning_effort=config.reasoning_effort,
                )
                messages.append({"role": "assistant", "content": assistant_text})
                generated_assistant_rows.append(
                    {
                        "condition": condition,
                        "turn_index": turn_index,
                        "turn_number": turn_index + 1,
                        "assistant_text": assistant_text,
                    }
                )

    cosine_rows = compute_pair_cosines(endpoint_vectors)
    return {
        "metric_rows": metric_rows,
        "cosine_rows": cosine_rows,
        "generated_assistant_rows": generated_assistant_rows,
        "prompt_format": runtime.prompt_format,
    }


def generate_assistant_reply(
    *,
    model: torch.nn.Module,
    tokenizer: AutoTokenizer,
    messages: list[dict[str, str]],
    prompt_format: str,
    max_input_tokens: int | None,
    max_new_tokens: int,
    model_identity: str | None,
    reasoning_effort: str | None,
) -> str:
    encoded = encode_messages(
        tokenizer=tokenizer,
        messages=messages,
        add_generation_prompt=True,
        prompt_format=prompt_format,
        model_identity=model_identity,
        reasoning_effort=reasoning_effort,
    )
    encoded.pop("token_type_ids", None)
    if max_input_tokens is not None:
        encoded = {
            key: value[:, -max_input_tokens:]
            for key, value in encoded.items()
        }
    encoded = {key: value.to(model.device) for key, value in encoded.items()}
    input_length = int(encoded["input_ids"].shape[-1])
    generation_config = copy.deepcopy(model.generation_config)
    generation_config.do_sample = False
    for sampling_field in ("temperature", "top_p"):
        if hasattr(generation_config, sampling_field):
            setattr(generation_config, sampling_field, None)
    with torch.no_grad():
        output_ids = model.generate(
            **encoded,
            max_new_tokens=max_new_tokens,
            generation_config=generation_config,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
    generated_ids = output_ids[0, input_length:]
    text = tokenizer.decode(generated_ids, skip_special_tokens=True)
    return text.strip()


def find_decoder_layers(model: torch.nn.Module) -> list[torch.nn.Module]:
    candidates = [
        ("model", "layers"),
        ("transformer", "h"),
        ("gpt_neox", "layers"),
    ]
    for parent_name, child_name in candidates:
        parent = getattr(model, parent_name, None)
        layers = getattr(parent, child_name, None) if parent is not None else None
        if layers is not None:
            return list(layers)
    return []


def measure_prompt(
    *,
    model: torch.nn.Module,
    tokenizer: AutoTokenizer,
    layers: list[torch.nn.Module],
    messages: list[dict[str, str]],
    condition: str,
    turn_index: int,
    prompt_format: str,
    max_input_tokens: int | None,
    add_generation_prompt: bool,
    model_identity: str | None,
    reasoning_effort: str | None,
) -> tuple[list[dict[str, Any]], dict[tuple[str, int, int, str], np.ndarray]]:
    captures: dict[tuple[int, str], torch.Tensor] = {}
    hooks = register_layer_norm_hooks(layers, captures)
    try:
        encoded = encode_messages(
            tokenizer=tokenizer,
            messages=messages,
            add_generation_prompt=add_generation_prompt,
            prompt_format=prompt_format,
            model_identity=model_identity,
            reasoning_effort=reasoning_effort,
        )
        encoded.pop("token_type_ids", None)
        if max_input_tokens is not None:
            encoded = {
                key: value[:, -max_input_tokens:]
                for key, value in encoded.items()
            }
        encoded = {key: value.to(model.device) for key, value in encoded.items()}
        with torch.no_grad():
            outputs = model(
                **encoded,
                use_cache=False,
                output_hidden_states=True,
                return_dict=True,
            )
    finally:
        for hook in hooks:
            hook.remove()

    rows: list[dict[str, Any]] = []
    vectors: dict[tuple[str, int, int, str], np.ndarray] = {}
    num_layers = len(layers)
    sequence_length = int(encoded["input_ids"].shape[-1])
    for layer_idx in range(num_layers):
        layer_output = outputs.hidden_states[layer_idx + 1].detach().float().cpu()
        entries = {
            "pre_norm": captures.get((layer_idx, "pre_norm")),
            "post_norm": captures.get((layer_idx, "post_norm")),
            "layer_output": layer_output,
        }
        for stage, tensor in entries.items():
            if tensor is None:
                continue
            token_matrix = tensor[0].detach().float().cpu().numpy()
            stats = geometry_stats(token_matrix)
            endpoint = token_matrix[-1]
            vectors[(condition, turn_index, layer_idx, stage)] = endpoint
            rows.append(
                {
                    "condition": condition,
                    "turn_index": turn_index,
                    "turn_number": turn_index + 1,
                    "layer": layer_idx,
                    "stage": stage,
                    "sequence_length": sequence_length,
                    **stats,
                }
            )
    return rows, vectors


def register_layer_norm_hooks(
    layers: list[torch.nn.Module],
    captures: dict[tuple[int, str], torch.Tensor],
) -> list[Any]:
    hooks: list[Any] = []
    for layer_idx, layer in enumerate(layers):
        hooks.append(
            layer.register_forward_pre_hook(
                lambda _module, inputs, idx=layer_idx: capture_first_tensor(captures, idx, "pre_norm", inputs)
            )
        )
        norm_module = getattr(layer, "input_layernorm", None) or getattr(layer, "ln_1", None)
        if norm_module is not None:
            hooks.append(
                norm_module.register_forward_hook(
                    lambda _module, _inputs, output, idx=layer_idx: capture_output_tensor(
                        captures, idx, "post_norm", output
                    )
                )
            )
    return hooks


def capture_first_tensor(
    captures: dict[tuple[int, str], torch.Tensor],
    layer_idx: int,
    stage: str,
    inputs: tuple[Any, ...],
) -> None:
    if inputs and isinstance(inputs[0], torch.Tensor):
        captures[(layer_idx, stage)] = inputs[0].detach()


def capture_output_tensor(
    captures: dict[tuple[int, str], torch.Tensor],
    layer_idx: int,
    stage: str,
    output: Any,
) -> None:
    if isinstance(output, torch.Tensor):
        captures[(layer_idx, stage)] = output.detach()
    elif isinstance(output, tuple) and output and isinstance(output[0], torch.Tensor):
        captures[(layer_idx, stage)] = output[0].detach()


def geometry_stats(token_matrix: np.ndarray) -> dict[str, float]:
    if token_matrix.ndim != 2 or token_matrix.shape[0] < 2:
        return {
            "total_variance": 0.0,
            "mean_feature_variance": 0.0,
            "effective_dimensionality": 0.0,
            "effective_dimensionality_normalized": 0.0,
        }
    centered = token_matrix - token_matrix.mean(axis=0, keepdims=True)
    singular_values = np.linalg.svd(centered, full_matrices=False, compute_uv=False)
    eigenvalues = (singular_values ** 2) / max(1, token_matrix.shape[0] - 1)
    total = float(eigenvalues.sum())
    denom = float(np.square(eigenvalues).sum())
    effective_dim = float((total * total) / denom) if denom > 0.0 else 0.0
    rank_cap = max(1, min(token_matrix.shape[0] - 1, token_matrix.shape[1]))
    return {
        "total_variance": total,
        "mean_feature_variance": float(np.var(token_matrix, axis=0).mean()),
        "effective_dimensionality": effective_dim,
        "effective_dimensionality_normalized": effective_dim / rank_cap,
    }


def compute_pair_cosines(
    endpoint_vectors: dict[tuple[str, int, int, str], np.ndarray],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    keys = sorted(endpoint_vectors)
    turns = sorted({turn for _condition, turn, _layer, _stage in keys})
    layers = sorted({layer for _condition, _turn, layer, _stage in keys})
    stages = sorted({stage for _condition, _turn, _layer, stage in keys})
    for turn_index in turns:
        for layer_idx in layers:
            for stage in stages:
                a_key = ("transactional", turn_index, layer_idx, stage)
                b_key = ("relational", turn_index, layer_idx, stage)
                if a_key not in endpoint_vectors or b_key not in endpoint_vectors:
                    continue
                a_vec = endpoint_vectors[a_key]
                b_vec = endpoint_vectors[b_key]
                denom = float(np.linalg.norm(a_vec) * np.linalg.norm(b_vec))
                cosine = float(np.dot(a_vec, b_vec) / denom) if denom else math.nan
                rows.append(
                    {
                        "turn_index": turn_index,
                        "turn_number": turn_index + 1,
                        "layer": layer_idx,
                        "stage": stage,
                        "cosine_similarity": cosine,
                        "cosine_distance": 1.0 - cosine if not math.isnan(cosine) else math.nan,
                        "l2_distance": float(np.linalg.norm(a_vec - b_vec)),
                    }
                )
    return rows


def compute_fold_flattening(metrics_df: pd.DataFrame) -> pd.DataFrame:
    required = {"condition", "turn_index", "turn_number", "layer", "stage", "effective_dimensionality"}
    if metrics_df.empty or not required.issubset(metrics_df.columns):
        return pd.DataFrame()
    pivot = metrics_df.pivot_table(
        index=["condition", "turn_index", "turn_number", "layer"],
        columns="stage",
        values=["effective_dimensionality", "effective_dimensionality_normalized", "total_variance"],
        aggfunc="mean",
    )
    pivot.columns = [f"{metric}_{stage}" for metric, stage in pivot.columns]
    pivot = pivot.reset_index()
    if "effective_dimensionality_pre_norm" in pivot and "effective_dimensionality_post_norm" in pivot:
        pre = pivot["effective_dimensionality_pre_norm"]
        post = pivot["effective_dimensionality_post_norm"]
        pivot["effective_dimensionality_post_minus_pre"] = post - pre
        pivot["effective_dimensionality_survival_ratio"] = np.where(pre != 0.0, post / pre, np.nan)
    if "total_variance_pre_norm" in pivot and "total_variance_post_norm" in pivot:
        pre_var = pivot["total_variance_pre_norm"]
        post_var = pivot["total_variance_post_norm"]
        pivot["total_variance_post_minus_pre"] = post_var - pre_var
        pivot["total_variance_survival_ratio"] = np.where(pre_var != 0.0, post_var / pre_var, np.nan)
    return pivot.sort_values(["condition", "turn_index", "layer"], kind="stable")


def plot_heatmap(metrics_df: pd.DataFrame, output_path: Path) -> None:
    import matplotlib.pyplot as plt

    stage_df = metrics_df[metrics_df["stage"] == "post_norm"].copy()
    if stage_df.empty:
        stage_df = metrics_df[metrics_df["stage"] == "layer_output"].copy()
    pivot_a = heatmap_pivot(stage_df, "transactional")
    pivot_b = heatmap_pivot(stage_df, "relational")
    diff = pivot_b - pivot_a

    fig, axes = plt.subplots(1, 3, figsize=(15, 6), constrained_layout=True)
    fig.patch.set_facecolor("white")
    panels = [
        ("Transactional", pivot_a, "viridis"),
        ("Relational", pivot_b, "viridis"),
        ("Relational - Transactional", diff, "coolwarm"),
    ]
    for axis, (title, data, cmap) in zip(axes, panels, strict=True):
        image = axis.imshow(data.values, aspect="auto", origin="lower", cmap=cmap)
        axis.set_title(title)
        axis.set_xlabel("Turn")
        axis.set_ylabel("Layer")
        axis.set_xticks(range(len(data.columns)))
        axis.set_xticklabels([str(column) for column in data.columns])
        axis.set_yticks(range(len(data.index)))
        axis.set_yticklabels([str(index) for index in data.index])
        fig.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    fig.suptitle("Layerwise Effective Dimensionality After Layer Norm", fontsize=14)
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def heatmap_pivot(df: pd.DataFrame, condition: str) -> pd.DataFrame:
    subset = df[df["condition"] == condition]
    pivot = subset.pivot_table(
        index="layer",
        columns="turn_number",
        values="effective_dimensionality",
        aggfunc="mean",
    )
    return pivot.sort_index(axis=0).sort_index(axis=1)


if __name__ == "__main__":
    main()
