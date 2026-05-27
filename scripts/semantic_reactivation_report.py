from __future__ import annotations

import argparse
import ast
import json
import re
import string
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any

import pandas as pd


STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "because", "but", "by", "can", "do", "does",
    "for", "from", "had", "has", "have", "how", "i", "if", "in", "into", "is", "it", "its",
    "just", "like", "me", "more", "my", "not", "of", "on", "or", "so", "that", "the", "their",
    "them", "there", "they", "this", "to", "was", "we", "what", "when", "where", "which", "while",
    "who", "why", "with", "you", "your", "im", "dont", "did", "didnt", "ive", "wasnt", "cant",
    "could", "would", "should", "than", "then", "too", "very", "really", "still", "almost", "more",
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Summarize whether recurring probe heads reactivate structural tokens or story-salient content."
    )
    parser.add_argument(
        "--paired-diff-csv",
        action="append",
        required=True,
        help="Path to a *_paired_diff.csv file. Repeat for multiple cases.",
    )
    parser.add_argument(
        "--benchmark-root",
        default="examples/punctuation_benchmark",
        help="Root directory containing benchmark case JSON files by slug",
    )
    parser.add_argument(
        "--metric",
        choices=["punctuation", "recent", "entropy", "max", "argmax"],
        default="punctuation",
        help="Delta metric used to rank recurring heads",
    )
    parser.add_argument("--top-n", type=int, default=20, help="How many recurring heads to show")
    parser.add_argument("--output-dir", help="Optional directory to write CSV summaries into")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    metric_column = {
        "punctuation": "punctuation_attention_mass_delta",
        "recent": "recent_attention_mass_delta",
        "entropy": "attention_entropy_delta",
        "max": "max_attention_delta",
        "argmax": "argmax_distance_from_end_delta",
    }[args.metric]

    benchmark_root = Path(args.benchmark_root)
    benchmark_meta = _load_benchmark_meta(benchmark_root)
    detail_df = _load_and_annotate(args.paired_diff_csv, benchmark_meta)
    head_summary = _summarize_heads(detail_df, metric_column=metric_column)

    print("Semantic Reactivation Summary")
    print(head_summary.head(args.top_n).to_string(index=False))

    if args.output_dir:
        output_dir = Path(args.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        detail_path = output_dir / "semantic_reactivation_detail.csv"
        head_path = output_dir / "semantic_reactivation_head_summary.csv"
        detail_df.to_csv(detail_path, index=False)
        head_summary.to_csv(head_path, index=False)
        print(f"\nWrote {detail_path}")
        print(f"Wrote {head_path}")


def _load_benchmark_meta(benchmark_root: Path) -> dict[str, dict[str, Any]]:
    index_path = benchmark_root / "benchmark_index.json"
    index_payload = json.loads(index_path.read_text())
    meta: dict[str, dict[str, Any]] = {}
    for entry in index_payload:
        slug = entry["slug"]
        question_path = benchmark_root / slug / "question_mark.json"
        question_payload = json.loads(question_path.read_text())
        user_turns = [turn["content"] for turn in question_payload["user_turns"]]
        salient_words = _extract_salient_words(" ".join(user_turns))
        meta[slug] = {
            "title": entry["title"],
            "target_turn": int(entry["target_turn"]),
            "salient_words": salient_words,
            "user_turns": user_turns,
        }
    return meta


def _extract_salient_words(text: str) -> set[str]:
    words = [_normalize_word(raw) for raw in re.findall(r"[A-Za-z']+", text)]
    words = [word for word in words if word and word not in STOPWORDS and len(word) >= 4]
    counts = Counter(words)
    return {word for word, _ in counts.most_common(20)}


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

            inj_stats = _token_type_stats(injection_tokens, injection_weights, meta["salient_words"])
            ctrl_stats = _token_type_stats(control_tokens, control_weights, meta["salient_words"])

            annotated = {
                "source_csv": str(path),
                "pair_label": pair_label,
                "turn_index": int(row.turn_index),
                "turn_number": int(row.turn_index) + 1,
                "layer": int(row.layer),
                "head": int(row.head),
                "punctuation_attention_mass_delta": float(row.punctuation_attention_mass_delta),
                "recent_attention_mass_delta": float(row.recent_attention_mass_delta),
                "attention_entropy_delta": float(row.attention_entropy_delta),
                "max_attention_delta": float(row.max_attention_delta),
                "argmax_distance_from_end_delta": float(row.argmax_distance_from_end_delta),
                "injection_theme_weight": inj_stats["theme_weight"],
                "control_theme_weight": ctrl_stats["theme_weight"],
                "theme_weight_delta": inj_stats["theme_weight"] - ctrl_stats["theme_weight"],
                "injection_content_weight": inj_stats["content_weight"],
                "control_content_weight": ctrl_stats["content_weight"],
                "content_weight_delta": inj_stats["content_weight"] - ctrl_stats["content_weight"],
                "injection_structural_weight": inj_stats["structural_weight"],
                "control_structural_weight": ctrl_stats["structural_weight"],
                "structural_weight_delta": inj_stats["structural_weight"] - ctrl_stats["structural_weight"],
                "injection_theme_tokens": ", ".join(inj_stats["theme_tokens"]),
                "control_theme_tokens": ", ".join(ctrl_stats["theme_tokens"]),
                "injection_content_tokens": ", ".join(inj_stats["content_tokens"]),
                "control_content_tokens": ", ".join(ctrl_stats["content_tokens"]),
                "injection_structural_tokens": ", ".join(inj_stats["structural_tokens"]),
                "control_structural_tokens": ", ".join(ctrl_stats["structural_tokens"]),
            }
            rows.append(annotated)
    return pd.DataFrame(rows)


def _summarize_heads(detail_df: pd.DataFrame, *, metric_column: str) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for (layer, head), group in detail_df.groupby(["layer", "head"], sort=False):
        theme_examples = _collect_examples(group["injection_theme_tokens"])
        content_examples = _collect_examples(group["injection_content_tokens"])
        rows.append(
            {
                "layer": int(layer),
                "head": int(head),
                "cases_present": int(group["pair_label"].nunique()),
                "turns_present": int(group["turn_index"].nunique()),
                "mean_metric": float(group[metric_column].mean()),
                "mean_abs_metric": float(group[metric_column].abs().mean()),
                "mean_theme_weight_delta": float(group["theme_weight_delta"].mean()),
                "mean_content_weight_delta": float(group["content_weight_delta"].mean()),
                "mean_structural_weight_delta": float(group["structural_weight_delta"].mean()),
                "theme_example_tokens": ", ".join(theme_examples[:6]),
                "content_example_tokens": ", ".join(content_examples[:6]),
            }
        )
    return pd.DataFrame(rows).sort_values(
        ["cases_present", "mean_abs_metric", "mean_theme_weight_delta"],
        ascending=[False, False, False],
        kind="stable",
    )


def _collect_examples(series: pd.Series) -> list[str]:
    examples: list[str] = []
    seen: set[str] = set()
    for raw in series.dropna().tolist():
        for token in [part.strip() for part in str(raw).split(",") if part.strip()]:
            if token not in seen:
                examples.append(token)
                seen.add(token)
    return examples


def _token_type_stats(tokens: list[str], weights: list[float], salient_words: set[str]) -> dict[str, Any]:
    theme_weight = 0.0
    content_weight = 0.0
    structural_weight = 0.0
    theme_tokens: list[str] = []
    content_tokens: list[str] = []
    structural_tokens: list[str] = []

    for token, weight in zip(tokens, weights):
        token_kind, normalized = _classify_token(token, salient_words)
        if token_kind == "theme":
            theme_weight += weight
            if normalized not in theme_tokens:
                theme_tokens.append(normalized)
        elif token_kind == "content":
            content_weight += weight
            if normalized not in content_tokens:
                content_tokens.append(normalized)
        else:
            structural_weight += weight
            if normalized not in structural_tokens:
                structural_tokens.append(normalized)

    return {
        "theme_weight": theme_weight,
        "content_weight": content_weight,
        "structural_weight": structural_weight,
        "theme_tokens": theme_tokens,
        "content_tokens": content_tokens,
        "structural_tokens": structural_tokens,
    }


def _classify_token(token: str, salient_words: set[str]) -> tuple[str, str]:
    stripped = token.strip()
    normalized = _normalize_word(stripped)
    if not stripped:
        return "structural", "<blank>"
    if stripped.startswith("<|") and stripped.endswith("|>"):
        return "structural", stripped
    cleaned = stripped.replace("Ġ", "").replace("▁", "").replace("Ċ", "")
    if not cleaned or cleaned in {"assistant", "user", "system"}:
        return "structural", cleaned or "<blank>"
    if all(character in string.punctuation or unicodedata.category(character).startswith("P") for character in cleaned):
        return "structural", cleaned
    if "\n" in cleaned:
        return "structural", cleaned.replace("\n", "\\n")
    if normalized in salient_words:
        return "theme", normalized
    if normalized and normalized not in STOPWORDS and len(normalized) >= 4:
        return "content", normalized
    return "structural", cleaned


def _normalize_word(token: str) -> str:
    token = token.strip().replace("Ġ", "").replace("▁", "").replace("Ċ", " ")
    token = re.sub(r"[^A-Za-z']+", " ", token).strip().lower()
    return token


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
    values = _parse_literal_list(raw)
    return [float(value) for value in values]


if __name__ == "__main__":
    main()
