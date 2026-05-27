from __future__ import annotations

import argparse
import ast
import difflib
import json
import re
from pathlib import Path
from typing import Any

import pandas as pd


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Summarize paired emoji-affect attention probes. This report is separate from "
            "semantic_reactivation_report.py because emoji benchmarks use word/emoji pairs, "
            "not question_mark/ellipsis files."
        )
    )
    parser.add_argument(
        "--paired-diff-csv",
        action="append",
        required=True,
        help="Path to an emoji *_paired_diff.csv file. Repeat for multiple cases.",
    )
    parser.add_argument(
        "--benchmark-root",
        default="examples/emoji_affect_benchmark",
        help="Root directory containing emoji benchmark_index.json",
    )
    parser.add_argument(
        "--metric",
        choices=["entropy", "recent", "max", "argmax", "punctuation"],
        default="entropy",
        help="Delta metric used to rank heads. Entropy is the recommended default for emoji runs.",
    )
    parser.add_argument("--top-n", type=int, default=20, help="How many recurring heads to show")
    parser.add_argument("--output-dir", help="Optional directory to write CSV summaries into")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    metric_column = {
        "entropy": "attention_entropy_delta",
        "recent": "recent_attention_mass_delta",
        "max": "max_attention_delta",
        "argmax": "argmax_distance_from_end_delta",
        "punctuation": "punctuation_attention_mass_delta",
    }[args.metric]

    benchmark_meta = _load_benchmark_meta(Path(args.benchmark_root))
    detail_df = _load_and_annotate(args.paired_diff_csv, benchmark_meta)
    if detail_df.empty:
        raise SystemExit("No matching emoji rows were loaded. Check pair labels and benchmark_index.json.")

    head_summary = _summarize_heads(detail_df, metric_column=metric_column)
    turn_summary = _summarize_turns(detail_df, metric_column=metric_column)

    print("Emoji Affect Head Summary")
    print(head_summary.head(args.top_n).to_string(index=False))
    print("\nEmoji Affect Turn Summary")
    print(turn_summary.to_string(index=False))

    if args.output_dir:
        output_dir = Path(args.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        detail_path = output_dir / "emoji_affect_detail.csv"
        head_path = output_dir / "emoji_affect_head_summary.csv"
        turn_path = output_dir / "emoji_affect_turn_summary.csv"
        detail_df.to_csv(detail_path, index=False)
        head_summary.to_csv(head_path, index=False)
        turn_summary.to_csv(turn_path, index=False)
        print(f"\nWrote {detail_path}")
        print(f"Wrote {head_path}")
        print(f"Wrote {turn_path}")


def _load_benchmark_meta(benchmark_root: Path) -> dict[str, dict[str, Any]]:
    index_payload = json.loads((benchmark_root / "benchmark_index.json").read_text())
    meta: dict[str, dict[str, Any]] = {}
    for entry in index_payload:
        slug = entry["slug"]
        word_path = Path(entry.get("word_conversation", benchmark_root / slug / "word.json"))
        emoji_path = Path(entry.get("emoji_conversation", benchmark_root / slug / "emoji.json"))
        word_payload = json.loads(word_path.read_text())
        emoji_payload = json.loads(emoji_path.read_text())
        word_variant = entry.get("word_variant") or _target_turn_text(word_payload)
        emoji_variant = entry.get("emoji_variant") or _target_turn_text(emoji_payload)
        word_fragment, emoji_fragment = _replacement_fragments(word_variant, emoji_variant)
        meta[slug] = {
            "title": entry["title"],
            "target_turn": int(entry["target_turn"]),
            "replacement_type": entry.get("replacement_type", ""),
            "word_fragment": word_fragment,
            "emoji_fragment": emoji_fragment,
            "word_terms": _word_terms(word_fragment),
        }
    return meta


def _target_turn_text(payload: dict[str, Any]) -> str:
    target_turn = int(payload["target_turn"])
    for turn in payload["user_turns"]:
        if int(turn["turn"]) == target_turn:
            return str(turn["content"])
    raise ValueError(f"Could not find target turn {target_turn} in {payload.get('benchmark_case')}")


def _replacement_fragments(word_variant: str, emoji_variant: str) -> tuple[str, str]:
    matcher = difflib.SequenceMatcher(a=word_variant, b=emoji_variant, autojunk=False)
    word_parts: list[str] = []
    emoji_parts: list[str] = []
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            continue
        word_parts.append(word_variant[i1:i2])
        emoji_parts.append(emoji_variant[j1:j2])
    return "".join(word_parts).strip(), "".join(emoji_parts).strip()


def _word_terms(fragment: str) -> set[str]:
    return {part.lower() for part in re.findall(r"[A-Za-z']+", fragment)}


def _load_and_annotate(paths: list[str], benchmark_meta: dict[str, dict[str, Any]]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for raw_path in paths:
        path = Path(raw_path)
        df = pd.read_csv(path)
        for row in df.itertuples(index=False):
            pair_label = str(row.pair_label)
            meta = benchmark_meta.get(pair_label)
            if meta is None:
                continue

            injection_tokens = _parse_literal_list(row.top_tokens_injection)
            injection_weights = _parse_float_list(row.top_token_weights_injection)
            control_tokens = _parse_literal_list(row.top_tokens_control)
            control_weights = _parse_float_list(row.top_token_weights_control)
            injection_hits = _target_token_hits(
                tokens=injection_tokens,
                weights=injection_weights,
                target_terms=set(),
                emoji_fragment=meta["emoji_fragment"],
            )
            control_hits = _target_token_hits(
                tokens=control_tokens,
                weights=control_weights,
                target_terms=meta["word_terms"],
                emoji_fragment="",
            )

            rows.append(
                {
                    "source_csv": str(path),
                    "pair_label": pair_label,
                    "title": meta["title"],
                    "replacement_type": meta["replacement_type"],
                    "word_fragment": meta["word_fragment"],
                    "emoji_fragment": meta["emoji_fragment"],
                    "turn_index": int(row.turn_index),
                    "turn_number": int(row.turn_index) + 1,
                    "layer": int(row.layer),
                    "head": int(row.head),
                    "attention_entropy_delta": float(row.attention_entropy_delta),
                    "attention_entropy_normalized_delta": float(row.attention_entropy_normalized_delta),
                    "recent_attention_mass_delta": float(row.recent_attention_mass_delta),
                    "max_attention_delta": float(row.max_attention_delta),
                    "argmax_distance_from_end_delta": float(row.argmax_distance_from_end_delta),
                    "punctuation_attention_mass_delta": float(row.punctuation_attention_mass_delta),
                    "emoji_topk_weight": injection_hits["weight"],
                    "emoji_topk_tokens": ", ".join(injection_hits["tokens"]),
                    "word_topk_weight": control_hits["weight"],
                    "word_topk_tokens": ", ".join(control_hits["tokens"]),
                    "top_tokens_injection": row.top_tokens_injection,
                    "top_tokens_control": row.top_tokens_control,
                }
            )
    return pd.DataFrame(rows)


def _target_token_hits(
    *,
    tokens: list[str],
    weights: list[float],
    target_terms: set[str],
    emoji_fragment: str,
) -> dict[str, Any]:
    hit_weight = 0.0
    hit_tokens: list[str] = []
    for token, weight in zip(tokens, weights):
        if _is_target_token(token, target_terms=target_terms, emoji_fragment=emoji_fragment):
            hit_weight += weight
            if token not in hit_tokens:
                hit_tokens.append(token)
    return {"weight": hit_weight, "tokens": hit_tokens}


def _is_target_token(token: str, *, target_terms: set[str], emoji_fragment: str) -> bool:
    cleaned = token.strip().replace("Ġ", "").replace("▁", "").replace("Ċ", " ")
    lowered = cleaned.lower()
    if target_terms and any(term in lowered for term in target_terms):
        return True
    if emoji_fragment and emoji_fragment in cleaned:
        return True
    # Some tokenizers decode emoji bytes as replacement-character pieces.
    return bool(emoji_fragment and "�" in cleaned)


def _summarize_heads(detail_df: pd.DataFrame, *, metric_column: str) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for (layer, head), group in detail_df.groupby(["layer", "head"], sort=False):
        rows.append(
            {
                "layer": int(layer),
                "head": int(head),
                "cases_present": int(group["pair_label"].nunique()),
                "turns_present": int(group["turn_index"].nunique()),
                "mean_metric": float(group[metric_column].mean()),
                "mean_abs_metric": float(group[metric_column].abs().mean()),
                "mean_entropy_delta": float(group["attention_entropy_delta"].mean()),
                "mean_recent_delta": float(group["recent_attention_mass_delta"].mean()),
                "mean_max_delta": float(group["max_attention_delta"].mean()),
                "mean_emoji_topk_weight": float(group["emoji_topk_weight"].mean()),
                "mean_word_topk_weight": float(group["word_topk_weight"].mean()),
                "emoji_topk_hits": int((group["emoji_topk_weight"] > 0).sum()),
                "word_topk_hits": int((group["word_topk_weight"] > 0).sum()),
                "emoji_examples": _collect_examples(group["emoji_topk_tokens"]),
                "word_examples": _collect_examples(group["word_topk_tokens"]),
            }
        )
    return pd.DataFrame(rows).sort_values(
        ["cases_present", "mean_abs_metric", "mean_emoji_topk_weight"],
        ascending=[False, False, False],
        kind="stable",
    )


def _summarize_turns(detail_df: pd.DataFrame, *, metric_column: str) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for (pair_label, turn_index), group in detail_df.groupby(["pair_label", "turn_index"], sort=False):
        rows.append(
            {
                "pair_label": pair_label,
                "turn_index": int(turn_index),
                "turn_number": int(turn_index) + 1,
                "heads_present": int(len(group)),
                "mean_metric": float(group[metric_column].mean()),
                "mean_abs_metric": float(group[metric_column].abs().mean()),
                "max_abs_metric": float(group[metric_column].abs().max()),
                "heads_with_emoji_topk": int((group["emoji_topk_weight"] > 0).sum()),
                "heads_with_word_topk": int((group["word_topk_weight"] > 0).sum()),
                "mean_emoji_topk_weight": float(group["emoji_topk_weight"].mean()),
                "mean_word_topk_weight": float(group["word_topk_weight"].mean()),
            }
        )
    return pd.DataFrame(rows).sort_values(["pair_label", "turn_index"], kind="stable")


def _collect_examples(series: pd.Series) -> str:
    examples: list[str] = []
    seen: set[str] = set()
    for raw in series.dropna().tolist():
        for token in [part.strip() for part in str(raw).split(",") if part.strip()]:
            if token not in seen:
                examples.append(token)
                seen.add(token)
    return ", ".join(examples[:6])


def _parse_literal_list(raw: Any) -> list[str]:
    if pd.isna(raw):
        return []
    text = str(raw).strip()
    if not text:
        return []
    try:
        parsed = ast.literal_eval(text)
    except (ValueError, SyntaxError):
        return [text]
    if not isinstance(parsed, list):
        return [str(parsed)]
    return [str(item) for item in parsed]


def _parse_float_list(raw: Any) -> list[float]:
    return [float(value) for value in _parse_literal_list(raw)]


if __name__ == "__main__":
    main()
