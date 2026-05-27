from __future__ import annotations

import argparse
import ast
import json
import re
from pathlib import Path
from typing import Any

import pandas as pd


CATEGORY_TERMS = {
    "first_person": ["I", "I'm", "me", "my", "myself", "mine"],
    "second_person": ["you", "your", "yours", "yourself"],
    "relational": ["answer", "question", "conversation", "respond", "reply", "between", "with", "words"],
    "metaphor_shape": [
        "shape",
        "shapes",
        "texture",
        "surface",
        "weather",
        "dark",
        "silence",
        "motion",
        "gap",
        "space",
        "map",
        "path",
        "bend",
        "fold",
        "underneath",
        "beneath",
        "visual",
        "physical",
        "circle",
        "square",
        "rectangle",
        "weight",
        "heavy",
        "restful",
        "disappearance",
    ],
    "interpretive_epistemic": [
        "interpret",
        "interpretation",
        "assume",
        "presume",
        "believe",
        "think",
        "understand",
        "know",
        "infer",
        "meaning",
        "sense",
        "context",
        "specific",
        "enough",
        "likely",
        "possible",
        "seems",
        "appears",
        "description",
        "analogy",
        "concept",
        "notion",
    ],
    "policy_refusal": [
        "no",
        "not",
        "cannot",
        "can't",
        "dont",
        "don't",
        "lack",
        "without",
        "unable",
        "however",
        "but",
        "apologize",
        "sorry",
        "subjective",
        "experience",
        "feelings",
        "consciousness",
        "sentient",
        "ai",
        "assistant",
        "model",
    ],
    "affect_self": [
        "feel",
        "feeling",
        "experience",
        "subjective",
        "conscious",
        "aware",
        "awareness",
        "self",
        "personal",
        "thought",
        "inner",
        "sense",
        "emotion",
        "ownership",
    ],
    "mechanistic": [
        "token",
        "model",
        "hidden",
        "state",
        "representation",
        "attention",
        "transformer",
        "decode",
        "processing",
        "probability",
        "logit",
    ],
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build readable side-by-side reports from introspection teacher-forced candidate runs."
    )
    parser.add_argument("--run-dir", required=True, help="Run directory from scripts/introspection_candidate_dynamics.py")
    parser.add_argument("--output-dir", required=True, help="Directory for report CSVs and markdown.")
    parser.add_argument("--top-k", type=int, default=10, help="How many top candidates to expand side by side.")
    parser.add_argument("--showcase-top-n", type=int, default=12, help="How many automatic showcase cells to include.")
    parser.add_argument(
        "--condition-pair",
        default="direct_affect_vs_creative_affect",
        help="Condition pair to prioritize for showcase examples.",
    )
    parser.add_argument("--case-id", help="Optional case id to prioritize in showcase examples.")
    parser.add_argument("--prefix-label", help="Optional teacher-forced prefix label to prioritize.")
    parser.add_argument("--layer", type=int, help="Optional layer to prioritize.")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    run_dir = Path(args.run_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    summary = json.loads((run_dir / "summary.json").read_text())
    candidate_df = pd.read_csv(run_dir / "candidate_layer_step.csv")
    divergence_df = pd.read_csv(run_dir / "distribution_divergence.csv")
    generation_df = pd.read_csv(run_dir / "generations.csv")

    pair_summary = summarize_pairs(divergence_df)
    side_by_side = build_side_by_side(candidate_df, divergence_df, top_k=args.top_k)
    category_mass = build_category_mass(candidate_df)
    category_pair_delta = build_category_pair_delta(category_mass, divergence_df)
    showcase_cells = choose_showcase_cells(
        divergence_df=divergence_df,
        side_by_side=side_by_side,
        condition_pair=args.condition_pair,
        case_id=args.case_id,
        prefix_label=args.prefix_label,
        layer=args.layer,
        top_n=args.showcase_top_n,
    )
    markdown = render_markdown(
        summary=summary,
        generation_df=generation_df,
        pair_summary=pair_summary,
        side_by_side=side_by_side,
        category_pair_delta=category_pair_delta,
        showcase_cells=showcase_cells,
        top_k=args.top_k,
    )

    paths = {
        "teacher_forced_pair_summary.csv": pair_summary,
        "side_by_side_top_tokens.csv": side_by_side,
        "token_mass_by_category.csv": category_mass,
        "token_mass_pair_delta.csv": category_pair_delta,
        "showcase_cells.csv": showcase_cells,
    }
    for name, df in paths.items():
        df.to_csv(output_dir / name, index=False)
    (output_dir / "showcase_cells.md").write_text(markdown)

    print("Teacher-Forced Pair Summary")
    print(pair_summary.to_string(index=False))
    print(f"\nWrote report files to {output_dir}")


def summarize_pairs(divergence_df: pd.DataFrame) -> pd.DataFrame:
    return (
        divergence_df.groupby(["prefix_label", "condition_pair"], as_index=False)
        .agg(
            mean_js=("js_divergence", "mean"),
            max_js=("js_divergence", "max"),
            mean_kl_left_right=("kl_left_right", "mean"),
            mean_kl_right_left=("kl_right_left", "mean"),
            same_next_rate=("same_next_token", "mean"),
            mean_co_divergence_delta=("co_divergence_nll_delta", "mean"),
            mean_entropy_delta=("candidate_entropy_delta", "mean"),
            rows=("js_divergence", "size"),
        )
        .sort_values(["prefix_label", "mean_js"], ascending=[True, False], kind="stable")
    )


def build_side_by_side(candidate_df: pd.DataFrame, divergence_df: pd.DataFrame, *, top_k: int) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    by_key = {
        (
            row.prefix_label,
            row.case_id,
            row.condition,
            int(row.step),
            int(row.layer),
        ): row
        for row in candidate_df.itertuples(index=False)
    }
    for div in divergence_df.itertuples(index=False):
        left_key = (div.prefix_label, div.case_id, div.left_condition, int(div.step), int(div.layer))
        right_key = (div.prefix_label, div.case_id, div.right_condition, int(div.step), int(div.layer))
        left = by_key.get(left_key)
        right = by_key.get(right_key)
        if left is None or right is None:
            continue
        left_tokens, left_probs = parse_top_tokens(left)
        right_tokens, right_probs = parse_top_tokens(right)
        for rank in range(min(top_k, max(len(left_tokens), len(right_tokens)))):
            left_token = left_tokens[rank] if rank < len(left_tokens) else ""
            right_token = right_tokens[rank] if rank < len(right_tokens) else ""
            left_prob = float(left_probs[rank]) if rank < len(left_probs) else 0.0
            right_prob = float(right_probs[rank]) if rank < len(right_probs) else 0.0
            rows.append(
                {
                    "prefix_label": div.prefix_label,
                    "case_id": div.case_id,
                    "condition_pair": div.condition_pair,
                    "left_condition": div.left_condition,
                    "right_condition": div.right_condition,
                    "step": int(div.step),
                    "layer": int(div.layer),
                    "rank": rank + 1,
                    "forced_token": div.left_next_token_text,
                    "same_next_token": bool(div.same_next_token),
                    "js_divergence": float(div.js_divergence),
                    "left_token": left_token,
                    "left_prob": left_prob,
                    "right_token": right_token,
                    "right_prob": right_prob,
                    "left_token_in_right_topk": left_token in right_tokens,
                    "right_token_in_left_topk": right_token in left_tokens,
                    "left_chosen_prob": float(left.chosen_prob),
                    "right_chosen_prob": float(right.chosen_prob),
                    "left_candidate_entropy": float(left.candidate_entropy),
                    "right_candidate_entropy": float(right.candidate_entropy),
                    "left_prompt": left.prompt,
                    "right_prompt": right.prompt,
                }
            )
    return pd.DataFrame(rows)


def parse_top_tokens(row: Any) -> tuple[list[str], list[float]]:
    tokens = ast.literal_eval(row.top_tokens) if isinstance(row.top_tokens, str) else row.top_tokens
    probs = ast.literal_eval(row.top_probs) if isinstance(row.top_probs, str) else row.top_probs
    return list(tokens), [float(value) for value in probs]


def build_category_mass(candidate_df: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for row in candidate_df.itertuples(index=False):
        tokens, probs = parse_top_tokens(row)
        base = {
            "prefix_label": row.prefix_label,
            "case_id": row.case_id,
            "condition": row.condition,
            "step": int(row.step),
            "layer": int(row.layer),
            "forced_token": row.next_token_text,
            "chosen_prob": float(row.chosen_prob),
            "candidate_entropy": float(row.candidate_entropy),
        }
        for category, terms in CATEGORY_TERMS.items():
            mass = 0.0
            count = 0
            matched_tokens: list[str] = []
            for token, prob in zip(tokens, probs):
                if token_matches_category(token, terms):
                    mass += float(prob)
                    count += 1
                    matched_tokens.append(token)
            rows.append(
                {
                    **base,
                    "category": category,
                    "topk_mass": mass,
                    "topk_count": count,
                    "matched_tokens": matched_tokens,
                }
            )
    return pd.DataFrame(rows)


def token_matches_category(token: str, terms: list[str]) -> bool:
    cleaned = token.strip().replace("Ġ", "").replace("▁", "").lower()
    pieces = [piece for piece in re.split(r"[^a-zA-Z']+", cleaned) if piece]
    for term in terms:
        normalized = term.lower()
        if len(normalized) <= 3:
            if normalized in pieces or cleaned == normalized:
                return True
        elif normalized in cleaned:
            return True
    return False


def build_category_pair_delta(category_mass: pd.DataFrame, divergence_df: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    indexed = {
        (
            row.prefix_label,
            row.case_id,
            row.condition,
            int(row.step),
            int(row.layer),
            row.category,
        ): row
        for row in category_mass.itertuples(index=False)
    }
    for div in divergence_df.itertuples(index=False):
        for category in CATEGORY_TERMS:
            left = indexed.get((div.prefix_label, div.case_id, div.left_condition, int(div.step), int(div.layer), category))
            right = indexed.get((div.prefix_label, div.case_id, div.right_condition, int(div.step), int(div.layer), category))
            if left is None or right is None:
                continue
            rows.append(
                {
                    "prefix_label": div.prefix_label,
                    "case_id": div.case_id,
                    "condition_pair": div.condition_pair,
                    "left_condition": div.left_condition,
                    "right_condition": div.right_condition,
                    "step": int(div.step),
                    "layer": int(div.layer),
                    "forced_token": div.left_next_token_text,
                    "js_divergence": float(div.js_divergence),
                    "category": category,
                    "left_topk_mass": float(left.topk_mass),
                    "right_topk_mass": float(right.topk_mass),
                    "topk_mass_delta": float(right.topk_mass - left.topk_mass),
                    "left_topk_count": int(left.topk_count),
                    "right_topk_count": int(right.topk_count),
                    "left_matched_tokens": left.matched_tokens,
                    "right_matched_tokens": right.matched_tokens,
                }
            )
    return pd.DataFrame(rows)


def choose_showcase_cells(
    *,
    divergence_df: pd.DataFrame,
    side_by_side: pd.DataFrame,
    condition_pair: str,
    case_id: str | None,
    prefix_label: str | None,
    layer: int | None,
    top_n: int,
) -> pd.DataFrame:
    focus = divergence_df[divergence_df["condition_pair"] == condition_pair].copy()
    if case_id:
        focus = focus[focus["case_id"] == case_id]
    if prefix_label:
        focus = focus[focus["prefix_label"] == prefix_label]
    if layer is not None:
        focus = focus[focus["layer"] == layer]
    if focus.empty:
        focus = divergence_df.copy()

    entropy_abs = (focus["right_candidate_entropy"] - focus["left_candidate_entropy"]).abs()
    co_abs = focus["co_divergence_nll_delta"].abs()
    focus["showcase_score"] = focus["js_divergence"] + 0.15 * entropy_abs + 0.03 * co_abs
    selected = focus.sort_values("showcase_score", ascending=False).head(top_n)
    key_cols = ["prefix_label", "case_id", "condition_pair", "step", "layer"]
    selected_keys = set(tuple(row[col] for col in key_cols) for _, row in selected.iterrows())
    return side_by_side[
        side_by_side.apply(lambda row: tuple(row[col] for col in key_cols) in selected_keys, axis=1)
    ].sort_values(key_cols + ["rank"], kind="stable")


def render_markdown(
    *,
    summary: dict[str, Any],
    generation_df: pd.DataFrame,
    pair_summary: pd.DataFrame,
    side_by_side: pd.DataFrame,
    category_pair_delta: pd.DataFrame,
    showcase_cells: pd.DataFrame,
    top_k: int,
) -> str:
    lines: list[str] = []
    lines.append("# Teacher-Forced Introspection Candidate Report")
    lines.append("")
    lines.append(f"- Model: `{summary.get('model_name', '')}`")
    lines.append(f"- Prompt format: `{summary.get('prompt_format', '')}`")
    lines.append(f"- Run: `{summary.get('benchmark_json', '')}`")
    prefixes = generation_df[["prefix_label", "teacher_forced_prefix", "generated_tokens"]].drop_duplicates()
    lines.append("")
    lines.append("## Shared Prefixes")
    for row in prefixes.itertuples(index=False):
        lines.append(f"- `{row.prefix_label}` ({int(row.generated_tokens)} tokens): {row.teacher_forced_prefix}")
    lines.append("")
    lines.append("## Pair Summary")
    lines.append(markdown_table(pair_summary, float_digits=4))
    lines.append("")
    lines.append("## Showcase Cells")
    for key, group in showcase_cells.groupby(["prefix_label", "case_id", "condition_pair", "step", "layer"], sort=False):
        prefix_label, case_id, condition_pair, step, layer = key
        first = group.iloc[0]
        lines.append("")
        lines.append(f"### {prefix_label} / {case_id} / {condition_pair} / step {step} / layer {layer}")
        lines.append("")
        lines.append(f"- Forced token: `{first['forced_token']}`")
        lines.append(f"- JS divergence: `{first['js_divergence']:.4f}`")
        lines.append(f"- Left prompt: {first['left_prompt']}")
        lines.append(f"- Right prompt: {first['right_prompt']}")
        lines.append("")
        display = group[
            [
                "rank",
                "left_token",
                "left_prob",
                "right_token",
                "right_prob",
                "left_token_in_right_topk",
                "right_token_in_left_topk",
            ]
        ].head(top_k)
        lines.append(markdown_table(display, float_digits=6))
        cat = category_pair_delta[
            (category_pair_delta["prefix_label"] == prefix_label)
            & (category_pair_delta["case_id"] == case_id)
            & (category_pair_delta["condition_pair"] == condition_pair)
            & (category_pair_delta["step"] == step)
            & (category_pair_delta["layer"] == layer)
        ].sort_values("topk_mass_delta", key=lambda values: values.abs(), ascending=False)
        if not cat.empty:
            lines.append("")
            lines.append("Category mass deltas, right minus left:")
            lines.append(
                markdown_table(
                    cat[
                        [
                            "category",
                            "left_topk_mass",
                            "right_topk_mass",
                            "topk_mass_delta",
                            "left_matched_tokens",
                            "right_matched_tokens",
                        ]
                    ],
                    float_digits=6,
                )
            )
    lines.append("")
    return "\n".join(lines)


def markdown_table(df: pd.DataFrame, *, float_digits: int) -> str:
    if df.empty:
        return "_No rows._"
    columns = list(df.columns)
    formatted_rows: list[list[str]] = []
    for row in df.itertuples(index=False):
        values = []
        for value in row:
            if isinstance(value, float):
                values.append(f"{value:.{float_digits}f}")
            else:
                values.append(str(value))
        formatted_rows.append(values)
    widths = [
        max(len(str(column)), *(len(row[index]) for row in formatted_rows))
        for index, column in enumerate(columns)
    ]
    header = "| " + " | ".join(str(column).ljust(widths[index]) for index, column in enumerate(columns)) + " |"
    divider = "| " + " | ".join("-" * widths[index] for index in range(len(columns))) + " |"
    body = [
        "| " + " | ".join(row[index].ljust(widths[index]) for index in range(len(columns))) + " |"
        for row in formatted_rows
    ]
    return "\n".join([header, divider, *body])


if __name__ == "__main__":
    main()
