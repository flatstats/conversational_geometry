from __future__ import annotations

import argparse
from pathlib import Path

from conversational_geometry import ExperimentConfig, HiddenStateExperiment, load_conversation, parse_capture_layers


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run a multi-turn hidden-state trajectory experiment.")
    parser.add_argument("--model", help="HF model id, e.g. meta-llama/Llama-3.1-8B-Instruct")
    parser.add_argument("--conversation", required=True, help="Path to a JSON conversation script")
    parser.add_argument("--output-dir", required=True, help="Directory where traces and summaries will be written")
    parser.add_argument("--injection-text", help="Default system prompt text to inject periodically")
    parser.add_argument("--injection-interval", type=int, default=128, help="Inject every N generated tokens")
    parser.add_argument("--max-new-tokens-per-turn", type=int, default=256, help="Maximum assistant tokens per turn")
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--greedy", action="store_true", help="Disable sampling and use argmax decoding")
    parser.add_argument(
        "--prompt-format",
        choices=["auto", "chat", "plain"],
        default="auto",
        help="How to serialize messages. auto uses chat templates when available, otherwise plain transcript format.",
    )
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
    parser.add_argument(
        "--single-injection-total-tokens",
        type=int,
        help="Inject the reminder exactly once after this many cumulative assistant tokens across the whole chat",
    )
    parser.add_argument(
        "--single-injection-after-turn",
        type=int,
        help="Inject the reminder once after this completed user turn number",
    )
    parser.add_argument(
        "--disable-injection",
        action="store_true",
        help="Disable all periodic and single-shot injection behavior.",
    )
    parser.add_argument("--ab-test", action="store_true", help="Run no-reminder and reminder conditions back to back")
    parser.add_argument(
        "--reset-prev-vectors-each-turn",
        action="store_true",
        help="Reset delta and cosine baselines at the start of each new user turn",
    )
    parser.add_argument("--seed", type=int, default=7)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    conversation_path = Path(args.conversation)
    scenario = load_conversation(conversation_path)
    meta = scenario.get("experiment_meta", {})
    model_name = args.model or meta.get("model")
    if not model_name:
        raise SystemExit("Provide --model or include 'model' in the conversation file.")
    injection_text = args.injection_text or meta.get("injection_prompt") or ""
    inject_after_turn = args.single_injection_after_turn
    if inject_after_turn is None:
        inject_after_turn = meta.get("injection_after_turn")

    run_specs = (
        [
            {
                "name": "A_no_injection",
                "disable_injection": True,
                "single_injection_after_turn": None,
                "single_injection_total_tokens": None,
            },
            {
                "name": f"B_injection_after_turn_{inject_after_turn}",
                "disable_injection": False,
                "single_injection_after_turn": inject_after_turn,
                "single_injection_total_tokens": None,
            },
        ]
        if args.ab_test
        else [
            {
                "name": "single_run",
                "disable_injection": args.disable_injection,
                "single_injection_after_turn": inject_after_turn,
                "single_injection_total_tokens": args.single_injection_total_tokens,
            }
        ]
    )

    for run_spec in run_specs:
        output_dir = Path(args.output_dir) / run_spec["name"] if args.ab_test else Path(args.output_dir)
        config = ExperimentConfig(
            model_name=model_name,
            conversation_path=conversation_path,
            output_dir=output_dir,
            injection_text=injection_text,
            injection_interval_tokens=args.injection_interval,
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
            reset_prev_vectors_each_turn=args.reset_prev_vectors_each_turn,
            single_injection_total_tokens=run_spec["single_injection_total_tokens"],
            single_injection_after_turn=run_spec["single_injection_after_turn"],
            disable_injection=run_spec["disable_injection"],
            prompt_format=args.prompt_format,
        )
        summary = HiddenStateExperiment(config).run()
        print(f"Run complete: {run_spec['name']}")
        print(f"Outputs written to {config.output_dir}")
        print(f"Completed {summary['num_turns']} turns with {summary['num_injections']} injections.")


if __name__ == "__main__":
    main()
