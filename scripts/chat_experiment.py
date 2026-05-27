from __future__ import annotations

import argparse
from pathlib import Path

from conversational_geometry.runner import ExperimentConfig, HiddenStateExperiment, load_conversation, parse_capture_layers


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run an interactive chat with a single reminder injection.")
    parser.add_argument("--model", required=True, help="HF model id, e.g. meta-llama/Llama-3.1-8B-Instruct")
    parser.add_argument("--conversation", required=True, help="Path to a JSON conversation script for initial messages")
    parser.add_argument("--output-dir", required=True, help="Directory where traces and summaries will be written")
    parser.add_argument("--injection-text", help="Reminder text to inject once")
    trigger_group = parser.add_mutually_exclusive_group(required=False)
    trigger_group.add_argument(
        "--single-injection-total-tokens",
        type=int,
        help="Inject once after this many cumulative assistant tokens across the full chat",
    )
    trigger_group.add_argument(
        "--single-injection-after-turn",
        type=int,
        help="Inject once before this 0-based user turn begins in the interactive chat",
    )
    parser.add_argument("--disable-injection", action="store_true", help="Run a no-injection interactive control")
    parser.add_argument("--max-new-tokens-per-turn", type=int, default=256, help="Maximum assistant tokens per turn")
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--greedy", action="store_true", help="Disable sampling and use argmax decoding")
    parser.add_argument("--device", default="auto", help="Transformers device_map value")
    parser.add_argument("--dtype", default="auto", choices=["auto", "float16", "bfloat16", "float32"])
    parser.add_argument("--capture-layers", help="Comma-separated transformer layer indices to record")
    parser.add_argument("--save-full-vectors", action="store_true", help="Persist captured vectors for PCA")
    parser.add_argument(
        "--save-attention-summaries",
        action="store_true",
        help="Persist compact per-head attention summaries for the last query token at captured layers",
    )
    parser.add_argument(
        "--attention-summary-top-k",
        type=int,
        default=3,
        help="How many top attended token positions to keep per head when saving attention summaries",
    )
    parser.add_argument(
        "--attention-recent-window",
        type=int,
        default=32,
        help="Window size used for recent-context attention mass in saved attention summaries",
    )
    parser.add_argument("--seed", type=int, default=7)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.disable_injection:
        if args.single_injection_total_tokens is not None or args.single_injection_after_turn is not None:
            raise SystemExit("--disable-injection cannot be combined with an injection trigger.")
    else:
        if args.injection_text is None:
            raise SystemExit("--injection-text is required unless --disable-injection is set.")
        if args.single_injection_total_tokens is None and args.single_injection_after_turn is None:
            raise SystemExit("Choose an injection trigger unless --disable-injection is set.")

    config = ExperimentConfig(
        model_name=args.model,
        conversation_path=Path(args.conversation),
        output_dir=Path(args.output_dir),
        injection_text=args.injection_text or "",
        max_new_tokens_per_turn=args.max_new_tokens_per_turn,
        temperature=args.temperature,
        top_p=args.top_p,
        do_sample=not args.greedy,
        device=args.device,
        dtype=args.dtype,
        capture_layers=parse_capture_layers(args.capture_layers),
        save_full_vectors=args.save_full_vectors,
        save_attention_summaries=args.save_attention_summaries,
        attention_summary_top_k=args.attention_summary_top_k,
        attention_recent_window=args.attention_recent_window,
        seed=args.seed,
        single_injection_total_tokens=args.single_injection_total_tokens,
        single_injection_after_turn=args.single_injection_after_turn,
        disable_injection=args.disable_injection,
    )
    experiment = HiddenStateExperiment(config)
    scenario = load_conversation(config.conversation_path)
    messages = [dict(message) for message in scenario.get("initial_messages", [])]
    traces = []
    injections = []
    turns_summary = []
    global_generated_tokens = 0
    reminder_injected = False
    turn_index = 0
    last_generation_trace = None

    print("Interactive chat started. Type /exit to finish.")
    if config.disable_injection:
        print("Injection mode: disabled (control run).")
    elif config.single_injection_total_tokens is not None:
        print(f"Single reminder threshold: {config.single_injection_total_tokens} assistant tokens.")
    else:
        print(f"Single reminder will be injected before user turn index {config.single_injection_after_turn}.")

    while True:
        display_turn = turn_index + 1
        user_text = input(f"\n[Turn {display_turn}] You: ").strip()
        if not user_text:
            continue
        if user_text == "/exit":
            break
        if (
            not config.disable_injection
            and not reminder_injected
            and config.single_injection_after_turn is not None
            and turn_index == config.single_injection_after_turn
        ):
            messages.append({"role": "system", "content": config.injection_text})
            post_trace = experiment._snapshot_context(
                messages=messages,
                turn_index=turn_index,
                injection_index=1,
                event="post_injection_reencode",
            )
            traces.append(post_trace)
            injections.append(
                {
                    "turn_index": turn_index,
                    "user_text": user_text,
                    "injection_index": 1,
                    "injected_before_turn": turn_index + 1,
                    "global_generated_tokens_before_injection": global_generated_tokens,
                    "generated_tokens_before_injection": None,
                    "injection_text": config.injection_text,
                    "before_trace_ref": last_generation_trace["trace_id"] if last_generation_trace else None,
                    "after_trace_ref": post_trace["trace_id"],
                    "jump_metrics": (
                        experiment._summarize_injection_jump(last_generation_trace, post_trace)
                        if last_generation_trace is not None
                        else {}
                    ),
                }
            )
            reminder_injected = True
            print(f"\n[Reminder injected before turn {display_turn}]")
        messages.append({"role": "user", "content": user_text})
        turn_result = experiment._run_turn(
            messages=messages,
            turn_index=turn_index,
            user_text=user_text,
            turn_config={},
            global_generated_tokens=global_generated_tokens,
            reminder_injected=reminder_injected,
        )
        traces.extend(turn_result["traces"])
        injections.extend(turn_result["injections"])
        turns_summary.append(turn_result["turn_summary"])
        messages.append({"role": "assistant", "content": turn_result["assistant_text"]})
        global_generated_tokens += turn_result["generated_tokens"]
        reminder_injected = turn_result["reminder_injected"]
        last_generation_trace = turn_result["last_generation_trace"]
        print(f"\n[Turn {display_turn}] Assistant: {turn_result['assistant_text']}")
        if turn_result["injections"]:
            print(f"\n[Reminder injected during turn {display_turn}]")
        turn_index += 1

    summary = {
        "model_name": config.model_name,
        "conversation_path": str(config.conversation_path),
        "output_dir": str(config.output_dir),
        "single_injection_total_tokens": config.single_injection_total_tokens,
        "single_injection_after_turn": config.single_injection_after_turn,
        "disable_injection": config.disable_injection,
        "default_injection_text": config.injection_text,
        "max_new_tokens_per_turn": config.max_new_tokens_per_turn,
        "num_turns": len(turns_summary),
        "num_injections": len(injections),
        "capture_layers": list(experiment._capture_layers()),
        "save_attention_summaries": config.save_attention_summaries,
        "attention_summary_top_k": config.attention_summary_top_k,
        "attention_recent_window": config.attention_recent_window,
        "turns": turns_summary,
        "final_messages": messages,
    }
    experiment._write_json("summary.json", summary)
    experiment._write_json("injections.json", injections)
    experiment._write_jsonl("traces.jsonl", traces)
    print(f"\nSaved run to {config.output_dir}")


if __name__ == "__main__":
    main()
