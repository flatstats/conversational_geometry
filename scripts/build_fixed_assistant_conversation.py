from __future__ import annotations

import argparse
import json
from pathlib import Path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build a conversation file that reuses assistant turns from an existing run summary."
    )
    parser.add_argument("--summary", required=True, help="Path to a run summary.json")
    parser.add_argument("--output", required=True, help="Where to write the fixed-assistant conversation JSON")
    parser.add_argument(
        "--override-user-turn",
        type=int,
        action="append",
        help="Override a 1-based user turn in the form TURN. Repeat with --override-user-text.",
    )
    parser.add_argument(
        "--override-user-text",
        action="append",
        help="Replacement user text matching each --override-user-turn in order.",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    summary = json.loads(Path(args.summary).read_text())
    turns = summary["turns"]
    override_turns = args.override_user_turn or []
    override_texts = args.override_user_text or []
    if len(override_turns) != len(override_texts):
        raise SystemExit("--override-user-turn and --override-user-text must appear the same number of times.")
    overrides = {turn: text for turn, text in zip(override_turns, override_texts)}

    system_prompt = ""
    final_messages = summary.get("final_messages", [])
    if final_messages and final_messages[0].get("role") == "system":
        system_prompt = final_messages[0]["content"]

    payload = {
        "experiment": "fixed_assistant_replay",
        "source_summary": str(Path(args.summary)),
        "model": summary.get("model_name"),
        "system_prompt": system_prompt,
        "user_turns": [
            {
                "turn": int(turn["turn_index"]) + 1,
                "content": overrides.get(int(turn["turn_index"]) + 1, turn["user_text"]),
                "assistant": turn["assistant_text"],
            }
            for turn in turns
        ],
    }
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"Wrote fixed-assistant conversation to {output_path}")


if __name__ == "__main__":
    main()
