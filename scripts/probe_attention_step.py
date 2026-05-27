from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from probe_attention import (
    _encode_messages,
    _load_generation_ids_by_turn,
    _reconstruct_turn_contexts,
    _resolve_shared_prompt_format,
    _resolve_shared_model_name,
    _summarize_attentions,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Probe one exact generation step from a completed run.")
    parser.add_argument("--run-dir", required=True, help="Run directory containing summary.json and traces.jsonl")
    parser.add_argument("--output", required=True, help="CSV path for the exact-step probe rows")
    parser.add_argument("--turn-index", required=True, type=int, help="0-based turn index to probe")
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument(
        "--probe-step",
        type=int,
        help="0-based generation step to probe directly",
    )
    target.add_argument(
        "--target-token",
        help="Substring to match in the generated token stream for this turn, e.g. 'connections'",
    )
    parser.add_argument(
        "--target-occurrence",
        type=int,
        default=1,
        help="1-based occurrence to use when --target-token matches multiple generated tokens",
    )
    parser.add_argument("--capture-layers", help="Comma-separated layer indices to summarize")
    parser.add_argument("--max-input-tokens", type=int, help="Keep only the last N prompt tokens when probing")
    parser.add_argument(
        "--prompt-format",
        choices=["auto", "chat", "plain"],
        help="Override message serialization. Defaults to the prompt_format saved in summary.json, or auto for older runs.",
    )
    parser.add_argument("--device", default="auto", help="Transformers device_map value")
    parser.add_argument("--dtype", default="auto", choices=["auto", "float16", "bfloat16", "float32"])
    parser.add_argument("--attention-summary-top-k", type=int, default=5)
    parser.add_argument("--attention-recent-window", type=int, default=32)
    parser.add_argument(
        "--report-tokens",
        type=int,
        default=24,
        help="How many nearby generated tokens to print around the matched step",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    run_dir = Path(args.run_dir)
    summary = json.loads((run_dir / "summary.json").read_text())
    run_specs = [{"run_dir": str(run_dir)}]
    model_name = _resolve_shared_model_name(run_specs)
    prompt_format = args.prompt_format or _resolve_shared_prompt_format(run_specs)

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    model_kwargs: dict[str, Any] = {
        "attn_implementation": "eager",
    }
    explicit_device: str | None = None
    if args.device not in {"cpu", "cuda"}:
        model_kwargs["device_map"] = args.device
    else:
        explicit_device = args.device
    if args.dtype != "auto":
        model_kwargs["torch_dtype"] = getattr(torch, args.dtype)
    model = AutoModelForCausalLM.from_pretrained(model_name, **model_kwargs)
    if explicit_device is not None:
        model = model.to(explicit_device)
    model.eval()

    requested_layers = _parse_capture_layers(args.capture_layers, model)
    turn_contexts = _reconstruct_turn_contexts(summary)
    generation_ids_by_turn = _load_generation_ids_by_turn(run_dir)
    token_ids = generation_ids_by_turn.get(args.turn_index, [])
    if not token_ids:
        raise ValueError(f"No generated token ids found for turn_index={args.turn_index}")

    probe_step = _resolve_probe_step(
        tokenizer=tokenizer,
        token_ids=token_ids,
        explicit_probe_step=args.probe_step,
        target_token=args.target_token,
        target_occurrence=args.target_occurrence,
    )

    messages = [dict(message) for message in turn_contexts[args.turn_index]]
    assistant_prefix = tokenizer.decode(token_ids[:probe_step], skip_special_tokens=True)
    if assistant_prefix:
        messages.append({"role": "assistant", "content": assistant_prefix})

    encoded = _encode_messages(
        tokenizer=tokenizer,
        model=model,
        prompt_format=prompt_format,
        messages=messages,
        max_input_tokens=args.max_input_tokens,
    )
    next_token_id = int(token_ids[probe_step])
    next_token_text = tokenizer.decode([next_token_id], skip_special_tokens=False)

    with torch.inference_mode():
        outputs = model(
            input_ids=encoded["input_ids"],
            attention_mask=encoded["attention_mask"],
            use_cache=False,
            output_attentions=True,
            return_dict=True,
        )

    rows = _summarize_attentions(
        attentions=outputs.attentions,
        input_ids=encoded["input_ids"],
        requested_layers=requested_layers,
        tokenizer=tokenizer,
        pair_label=run_dir.name,
        condition="single",
        run_dir=str(run_dir),
        turn_index=args.turn_index,
        probe_step=probe_step,
        probe_kind="generation",
        next_token_id=next_token_id,
        next_token_text=next_token_text,
        top_k=args.attention_summary_top_k,
        recent_window=args.attention_recent_window,
    )

    output_path = Path(args.output)
    detail_df = pd.DataFrame(rows).sort_values(["layer", "head"])
    detail_df.to_csv(output_path, index=False)
    print(f"Wrote {output_path}")
    _print_step_context(
        tokenizer=tokenizer,
        token_ids=token_ids,
        probe_step=probe_step,
        report_tokens=args.report_tokens,
    )


def _resolve_probe_step(
    *,
    tokenizer: AutoTokenizer,
    token_ids: list[int],
    explicit_probe_step: int | None,
    target_token: str | None,
    target_occurrence: int,
) -> int:
    if explicit_probe_step is not None:
        if explicit_probe_step < 0 or explicit_probe_step >= len(token_ids):
            raise ValueError(
                f"--probe-step must be between 0 and {len(token_ids) - 1}, got {explicit_probe_step}"
            )
        return explicit_probe_step

    assert target_token is not None
    occurrence = max(1, int(target_occurrence))
    decoded_tokens = [tokenizer.decode([token_id], skip_special_tokens=False) for token_id in token_ids]
    matches = [
        index
        for index, token_text in enumerate(decoded_tokens)
        if target_token.lower() in token_text.lower()
    ]
    if not matches:
        raise ValueError(f"Could not find token containing {target_token!r} in generated token stream.")
    if occurrence > len(matches):
        raise ValueError(
            f"Found only {len(matches)} match(es) for {target_token!r}; cannot select occurrence {occurrence}."
        )
    return int(matches[occurrence - 1])


def _parse_capture_layers(capture_layers: str | None, model: AutoModelForCausalLM) -> tuple[int, ...]:
    if capture_layers:
        values = tuple(int(chunk.strip()) for chunk in capture_layers.split(",") if chunk.strip())
        if values:
            return values
    layer_count = int(model.config.num_hidden_layers)
    return (0, layer_count // 2, layer_count - 1)


def _print_step_context(
    *,
    tokenizer: AutoTokenizer,
    token_ids: list[int],
    probe_step: int,
    report_tokens: int,
) -> None:
    decoded_tokens = [tokenizer.decode([token_id], skip_special_tokens=False) for token_id in token_ids]
    start = max(0, probe_step - max(1, report_tokens // 2))
    end = min(len(decoded_tokens), start + max(1, report_tokens))
    print(f"Matched generation step: {probe_step}")
    for index in range(start, end):
        marker = ">>" if index == probe_step else "  "
        print(f"{marker} {index:03d}: {decoded_tokens[index]!r}")


if __name__ == "__main__":
    main()
