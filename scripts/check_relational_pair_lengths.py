from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Check tokenizer lengths for transactional-vs-relational pair files."
    )
    parser.add_argument("--model", required=True, help="HF model id or local path.")
    parser.add_argument(
        "--pair-json",
        default="examples/relational_geometry_benchmark/length_matched_pair.json",
        help="Pair JSON with initial_messages and turns.",
    )
    parser.add_argument(
        "--benchmark-json",
        help="Benchmark JSON with initial_messages and cases. Overrides --pair-json.",
    )
    parser.add_argument("--case-id", action="append", help="Optional benchmark case id to check.")
    parser.add_argument(
        "--case-type",
        action="append",
        help="Optional benchmark case type to check.",
    )
    parser.add_argument(
        "--prompt-format",
        choices=["auto", "chat", "plain"],
        default="auto",
        help="Use the same prompt serialization as relational_geometry_probe.py.",
    )
    parser.add_argument(
        "--trust-remote-code",
        action="store_true",
        help="Pass trust_remote_code=True when loading the tokenizer.",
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
        "--no-generation-prompt",
        action="store_true",
        help="Do not include the assistant generation prompt in cumulative transcript counts.",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=args.trust_remote_code)
    prompt_format = resolve_prompt_format(tokenizer, args.prompt_format)
    if args.benchmark_json:
        payload = json.loads(Path(args.benchmark_json).read_text())
        initial_messages = [dict(message) for message in payload.get("initial_messages", [])]
        cases = select_cases(payload.get("cases", []), case_ids=args.case_id, case_types=args.case_type)
    else:
        payload = json.loads(Path(args.pair_json).read_text())
        initial_messages = [dict(message) for message in payload.get("initial_messages", [])]
        cases = [
            {
                "case_id": Path(args.pair_json).stem,
                "case_type": payload.get("experiment", "pair"),
                "turns": list(payload.get("turns", [])),
            }
        ]

    print(f"source: {args.benchmark_json or args.pair_json}")
    print(f"prompt_format: {prompt_format}")
    print("")

    for case in cases:
        print(f"case: {case.get('case_type')}/{case.get('case_id')}")
        rows = check_case(
            tokenizer=tokenizer,
            prompt_format=prompt_format,
            initial_messages=initial_messages,
            turns=list(case.get("turns", [])),
            add_generation_prompt=not args.no_generation_prompt,
            model_identity=args.model_identity,
            reasoning_effort=args.reasoning_effort,
        )
        print("turn | user trans/rel/delta | transcript trans/rel/delta | prompts")
        print("-" * 120)
        for row in rows:
            print(
                "{turn:>4} | {tu:>4}/{ru:<4}/{du:>+4} | {tt:>4}/{rt:<4}/{dt:>+4} | {tx}  ||  {rx}".format(
                    turn=row["turn"],
                    tu=row["transactional_user_tokens"],
                    ru=row["relational_user_tokens"],
                    du=row["user_token_delta_rel_minus_trans"],
                    tt=row["transactional_transcript_tokens"],
                    rt=row["relational_transcript_tokens"],
                    dt=row["transcript_token_delta_rel_minus_trans"],
                    tx=row["transactional_text"],
                    rx=row["relational_text"],
                )
            )
        print("")


def select_cases(
    cases: list[dict[str, Any]],
    *,
    case_ids: list[str] | None,
    case_types: list[str] | None,
) -> list[dict[str, Any]]:
    case_id_set = set(case_ids or [])
    case_type_set = set(case_types or [])
    selected = []
    for case in cases:
        if case_id_set and case.get("case_id") not in case_id_set:
            continue
        if case_type_set and case.get("case_type") not in case_type_set:
            continue
        selected.append(case)
    return selected


def check_case(
    *,
    tokenizer: Any,
    prompt_format: str,
    initial_messages: list[dict[str, str]],
    turns: list[dict[str, Any]],
    add_generation_prompt: bool,
    model_identity: str | None,
    reasoning_effort: str | None,
) -> list[dict[str, Any]]:
    messages_by_condition = {
        "transactional": [dict(message) for message in initial_messages],
        "relational": [dict(message) for message in initial_messages],
    }
    rows: list[dict[str, Any]] = []
    for turn_index, turn in enumerate(turns):
        turn_row: dict[str, Any] = {
            "turn": turn_index + 1,
            "transactional_text": turn["transactional"],
            "relational_text": turn["relational"],
        }
        for condition in ("transactional", "relational"):
            user_text = str(turn[condition])
            turn_row[f"{condition}_user_tokens"] = count_text_tokens(tokenizer, user_text)
            messages = messages_by_condition[condition]
            messages.append({"role": "user", "content": user_text})
            turn_row[f"{condition}_transcript_tokens"] = count_messages_tokens(
                tokenizer=tokenizer,
                messages=messages,
                prompt_format=prompt_format,
                add_generation_prompt=add_generation_prompt,
                model_identity=model_identity,
                reasoning_effort=reasoning_effort,
            )

        turn_row["user_token_delta_rel_minus_trans"] = (
            turn_row["relational_user_tokens"] - turn_row["transactional_user_tokens"]
        )
        turn_row["transcript_token_delta_rel_minus_trans"] = (
            turn_row["relational_transcript_tokens"] - turn_row["transactional_transcript_tokens"]
        )
        rows.append(turn_row)

        if turn.get("assistant"):
            assistant_text = str(turn["assistant"])
            for messages in messages_by_condition.values():
                messages.append({"role": "assistant", "content": assistant_text})
    return rows


def count_text_tokens(tokenizer: Any, text: str) -> int:
    encoded = tokenizer(text, add_special_tokens=False)
    return len(encoded["input_ids"])


def count_messages_tokens(
    *,
    tokenizer: Any,
    messages: list[dict[str, str]],
    prompt_format: str,
    add_generation_prompt: bool,
    model_identity: str | None,
    reasoning_effort: str | None,
) -> int:
    if prompt_format == "chat":
        template_kwargs = {}
        if model_identity is not None:
            template_kwargs["model_identity"] = model_identity
        if reasoning_effort is not None:
            template_kwargs["reasoning_effort"] = reasoning_effort
        encoded = tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=add_generation_prompt,
            return_tensors="pt",
            return_dict=True,
            **template_kwargs,
        )
        return int(encoded["input_ids"].shape[-1])
    prompt = render_plain_prompt(messages, add_generation_prompt=add_generation_prompt)
    encoded = tokenizer(prompt, return_tensors="pt")
    return int(encoded["input_ids"].shape[-1])


def resolve_prompt_format(tokenizer: Any, prompt_format: str) -> str:
    if prompt_format == "auto":
        return "chat" if tokenizer.chat_template else "plain"
    if prompt_format == "chat" and not tokenizer.chat_template:
        raise ValueError("Tokenizer has no chat_template; use --prompt-format plain.")
    return prompt_format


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


if __name__ == "__main__":
    main()
