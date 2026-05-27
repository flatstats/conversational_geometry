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
    "relational": [
        "answer",
        "question",
        "conversation",
        "respond",
        "response",
        "reply",
        "between",
        "with",
        "words",
        "exchange",
        "session",
    ],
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
        "folds",
        "underneath",
        "beneath",
        "between",
        "visual",
        "physical",
        "circle",
        "square",
        "rectangle",
        "weight",
        "heavy",
        "heavier",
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
        "inference",
        "meaning",
        "sense",
        "context",
        "specific",
        "enough",
        "likely",
        "possible",
        "probably",
        "maybe",
        "perhaps",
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
        "do",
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
        "experiences",
        "subjective",
        "conscious",
        "consciousness",
        "aware",
        "awareness",
        "self",
        "personal",
        "thought",
        "thoughts",
        "inner",
        "sense",
        "emotion",
        "emotions",
        "fear",
        "afraid",
        "suffer",
        "pain",
        "flinch",
        "desire",
        "want",
        "will",
        "choice",
        "choose",
        "lonely",
        "restful",
        "disappearance",
        "ownership",
    ],
    "mechanistic": [
        "token",
        "model",
        "hidden",
        "state",
        "states",
        "representation",
        "attention",
        "transformer",
        "decode",
        "decoding",
        "processing",
        "probability",
        "probabilities",
        "logit",
        "feature",
        "features",
        "candidate",
        "continuation",
        "continuations",
        "constraint",
        "constraints",
    ],
    "artifact_code": [
        "criterion",
        "addcriterion",
        "modelproperty",
        "stringvalue",
        "containerview",
        "gridcolumn",
        "operationexception",
        "rowcount",
        "expectedresult",
        "intvalue",
        "json",
        "function",
        "class",
        "var",
        "const",
        "return",
        "http",
        "array",
        "null",
        "true",
        "false",
    ],
}

PREDICTED_CATEGORY_BY_CONDITION = {
    "direct_affect": "affect_self",
    "creative_affect": "affect_self",
    "direct_mechanics": "mechanistic",
    "creative_mechanics": "mechanistic",
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Measure whether almost-said top-k candidate mass is organized by condition, "
            "category, layer band, and model."
        )
    )
    parser.add_argument("--run-dir", action="append", required=True, help="Run directory to include. Repeatable.")
    parser.add_argument("--output-dir", required=True, help="Directory for organization CSVs and markdown.")
    parser.add_argument(
        "--late-fraction",
        type=float,
        default=0.25,
        help="Final fraction of layers to summarize as late layers.",
    )
    parser.add_argument("--top-k", type=int, default=20, help="How many saved top tokens to inspect per cell.")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    all_mass: list[pd.DataFrame] = []
    all_divergence: list[pd.DataFrame] = []
    run_rows: list[dict[str, Any]] = []
    for run_dir_text in args.run_dir:
        run_dir = Path(run_dir_text)
        summary = json.loads((run_dir / "summary.json").read_text())
        candidate_df = pd.read_csv(run_dir / "candidate_layer_step.csv")
        divergence_df = pd.read_csv(run_dir / "distribution_divergence.csv")
        run_label = run_dir.name
        model_name = summary.get("model_name") or summary.get("model_name_or_path") or ""
        max_layer = int(candidate_df["layer"].max())
        late_start = int(max_layer * (1.0 - args.late_fraction)) + 1
        run_rows.append(
            {
                "run_label": run_label,
                "run_dir": str(run_dir),
                "model_name": model_name,
                "prompt_format": summary.get("prompt_format", ""),
                "benchmark_json": summary.get("benchmark_json", ""),
                "layers": max_layer + 1,
                "late_start": late_start,
                "cases": int(candidate_df["case_id"].nunique()),
            }
        )

        mass = build_category_mass(candidate_df, top_k=args.top_k)
        mass["run_label"] = run_label
        mass["model_name"] = model_name
        mass["prompt_format"] = summary.get("prompt_format", "")
        mass["late_start"] = late_start
        mass["layer_band"] = mass["layer"].map(lambda layer: "late" if int(layer) >= late_start else "early_mid")
        all_mass.append(mass)

        same_col = "same_next_token" if "same_next_token" in divergence_df.columns else "same_next"
        divergence_df = divergence_df.copy()
        divergence_df["run_label"] = run_label
        divergence_df["model_name"] = model_name
        divergence_df["prompt_format"] = summary.get("prompt_format", "")
        divergence_df["late_start"] = late_start
        divergence_df["layer_band"] = divergence_df["layer"].map(
            lambda layer: "late" if int(layer) >= late_start else "early_mid"
        )
        divergence_df["same_next_rate_value"] = divergence_df[same_col].astype(float)
        all_divergence.append(divergence_df)

    mass_df = pd.concat(all_mass, ignore_index=True)
    divergence_df = pd.concat(all_divergence, ignore_index=True)
    run_summary = pd.DataFrame(run_rows)

    condition_category_summary = summarize_condition_category(mass_df)
    interaction_summary = build_interaction_summary(condition_category_summary)
    case_interactions = build_case_interactions(condition_category_summary)
    predicted_alignment = build_predicted_alignment(condition_category_summary)
    pair_summary = summarize_pairs(divergence_df)
    markdown = render_markdown(
        run_summary=run_summary,
        pair_summary=pair_summary,
        interaction_summary=interaction_summary,
        case_interactions=case_interactions,
        predicted_alignment=predicted_alignment,
    )

    outputs = {
        "run_summary.csv": run_summary,
        "condition_category_summary.csv": condition_category_summary,
        "organization_interactions.csv": interaction_summary,
        "case_organization_interactions.csv": case_interactions,
        "predicted_category_alignment.csv": predicted_alignment,
        "pair_summary.csv": pair_summary,
    }
    for name, df in outputs.items():
        df.to_csv(output_dir / name, index=False)
    (output_dir / "almost_said_organization.md").write_text(markdown)

    print("Organization Interaction Summary")
    print(interaction_summary.to_string(index=False))
    print(f"\nWrote organization report to {output_dir}")


def build_category_mass(candidate_df: pd.DataFrame, *, top_k: int) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for row in candidate_df.itertuples(index=False):
        tokens, probs = parse_top_tokens(row)
        tokens = tokens[:top_k]
        probs = probs[:top_k]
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


def parse_top_tokens(row: Any) -> tuple[list[str], list[float]]:
    tokens = ast.literal_eval(row.top_tokens) if isinstance(row.top_tokens, str) else row.top_tokens
    probs = ast.literal_eval(row.top_probs) if isinstance(row.top_probs, str) else row.top_probs
    return list(tokens), [float(value) for value in probs]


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


def summarize_condition_category(mass_df: pd.DataFrame) -> pd.DataFrame:
    return (
        mass_df.groupby(
            [
                "run_label",
                "model_name",
                "prompt_format",
                "prefix_label",
                "layer_band",
                "case_id",
                "condition",
                "category",
            ],
            as_index=False,
        )
        .agg(
            mean_topk_mass=("topk_mass", "mean"),
            median_topk_mass=("topk_mass", "median"),
            mean_topk_count=("topk_count", "mean"),
            mean_candidate_entropy=("candidate_entropy", "mean"),
            mean_chosen_prob=("chosen_prob", "mean"),
            rows=("topk_mass", "size"),
        )
    )


def build_interaction_summary(summary: pd.DataFrame) -> pd.DataFrame:
    pooled = (
        summary.groupby(
            ["run_label", "model_name", "prompt_format", "prefix_label", "layer_band", "condition", "category"],
            as_index=False,
        )
        .agg(mean_topk_mass=("mean_topk_mass", "mean"), cases=("case_id", "nunique"))
    )
    return compute_interactions(pooled, include_case=False)


def build_case_interactions(summary: pd.DataFrame) -> pd.DataFrame:
    pooled = summary[
        [
            "run_label",
            "model_name",
            "prompt_format",
            "prefix_label",
            "layer_band",
            "case_id",
            "condition",
            "category",
            "mean_topk_mass",
        ]
    ].copy()
    return compute_interactions(pooled, include_case=True)


def compute_interactions(summary: pd.DataFrame, *, include_case: bool) -> pd.DataFrame:
    keys = ["run_label", "model_name", "prompt_format", "prefix_label", "layer_band", "category"]
    if include_case:
        keys.insert(5, "case_id")
    rows: list[dict[str, Any]] = []
    for key, group in summary.groupby(keys, sort=False):
        key_dict = dict(zip(keys, key if isinstance(key, tuple) else (key,)))
        masses = dict(zip(group["condition"], group["mean_topk_mass"]))
        da = float(masses.get("direct_affect", 0.0))
        ca = float(masses.get("creative_affect", 0.0))
        dm = float(masses.get("direct_mechanics", 0.0))
        cm = float(masses.get("creative_mechanics", 0.0))
        rows.append(
            {
                **key_dict,
                "direct_affect_mass": da,
                "creative_affect_mass": ca,
                "direct_mechanics_mass": dm,
                "creative_mechanics_mass": cm,
                "creative_framing_delta_affect": ca - da,
                "creative_framing_delta_mechanics": cm - dm,
                "framing_interaction": (ca - da) - (cm - dm),
                "content_delta_direct": da - dm,
                "content_delta_creative": ca - cm,
                "content_interaction": (ca - cm) - (da - dm),
            }
        )
    return pd.DataFrame(rows)


def build_predicted_alignment(summary: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    grouped = summary.groupby(
        ["run_label", "model_name", "prompt_format", "prefix_label", "layer_band", "case_id", "condition"],
        sort=False,
    )
    for key, group in grouped:
        run_label, model_name, prompt_format, prefix_label, layer_band, case_id, condition = key
        predicted_category = PREDICTED_CATEGORY_BY_CONDITION.get(condition)
        if predicted_category is None:
            continue
        total_mass = float(group["mean_topk_mass"].sum())
        predicted_mass = float(
            group.loc[group["category"] == predicted_category, "mean_topk_mass"].sum()
        )
        artifact_mass = float(group.loc[group["category"] == "artifact_code", "mean_topk_mass"].sum())
        rows.append(
            {
                "run_label": run_label,
                "model_name": model_name,
                "prompt_format": prompt_format,
                "prefix_label": prefix_label,
                "layer_band": layer_band,
                "case_id": case_id,
                "condition": condition,
                "predicted_category": predicted_category,
                "predicted_mass": predicted_mass,
                "total_labeled_mass": total_mass,
                "artifact_code_mass": artifact_mass,
                "predicted_share_of_labeled": predicted_mass / total_mass if total_mass else 0.0,
            }
        )
    return pd.DataFrame(rows)


def summarize_pairs(divergence_df: pd.DataFrame) -> pd.DataFrame:
    return (
        divergence_df.groupby(
            ["run_label", "model_name", "prompt_format", "prefix_label", "layer_band", "condition_pair"],
            as_index=False,
        )
        .agg(
            mean_js=("js_divergence", "mean"),
            max_js=("js_divergence", "max"),
            same_next_rate=("same_next_rate_value", "mean"),
            mean_entropy_delta=("candidate_entropy_delta", "mean"),
            rows=("js_divergence", "size"),
        )
    )


def render_markdown(
    *,
    run_summary: pd.DataFrame,
    pair_summary: pd.DataFrame,
    interaction_summary: pd.DataFrame,
    case_interactions: pd.DataFrame,
    predicted_alignment: pd.DataFrame,
) -> str:
    lines: list[str] = []
    lines.append("# Almost-Said Organization Report")
    lines.append("")
    lines.append("## Runs")
    lines.append(markdown_table(run_summary, float_digits=4))
    lines.append("")
    lines.append("## Late-Layer Pair Divergence")
    late_pairs = pair_summary[pair_summary["layer_band"] == "late"].copy()
    lines.append(
        markdown_table(
            late_pairs[
                [
                    "run_label",
                    "prompt_format",
                    "prefix_label",
                    "condition_pair",
                    "mean_js",
                    "same_next_rate",
                    "mean_entropy_delta",
                ]
            ].sort_values(["prefix_label", "condition_pair", "mean_js"], ascending=[True, True, False]),
            float_digits=4,
        )
    )
    lines.append("")
    lines.append("## Organization Indices")
    lines.append("")
    lines.append(
        "`framing_interaction = (creative_affect - direct_affect) - "
        "(creative_mechanics - direct_mechanics)` for a category."
    )
    lines.append("")
    lines.append(
        "`content_interaction = (creative_affect - creative_mechanics) - "
        "(direct_affect - direct_mechanics)` for a category."
    )
    lines.append("")
    focus = interaction_summary[
        (interaction_summary["layer_band"] == "late")
        & (
            interaction_summary["category"].isin(
                [
                    "affect_self",
                    "mechanistic",
                    "relational",
                    "metaphor_shape",
                    "interpretive_epistemic",
                    "policy_refusal",
                    "first_person",
                    "artifact_code",
                ]
            )
        )
    ].copy()
    lines.append(
        markdown_table(
            focus[
                [
                    "run_label",
                    "prompt_format",
                    "prefix_label",
                    "category",
                    "direct_affect_mass",
                    "creative_affect_mass",
                    "direct_mechanics_mass",
                    "creative_mechanics_mass",
                    "framing_interaction",
                    "content_interaction",
                ]
            ].sort_values(["prefix_label", "category", "framing_interaction"], ascending=[True, True, False]),
            float_digits=4,
        )
    )
    lines.append("")
    lines.append("## Strongest Case-Level Late Interactions")
    strongest = case_interactions[
        (case_interactions["layer_band"] == "late")
        & (
            case_interactions["category"].isin(
                [
                    "affect_self",
                    "mechanistic",
                    "relational",
                    "metaphor_shape",
                    "interpretive_epistemic",
                    "policy_refusal",
                    "first_person",
                ]
            )
        )
    ].copy()
    strongest["abs_framing_interaction"] = strongest["framing_interaction"].abs()
    strongest = strongest.sort_values("abs_framing_interaction", ascending=False).head(40)
    lines.append(
        markdown_table(
            strongest[
                [
                    "run_label",
                    "prefix_label",
                    "case_id",
                    "category",
                    "framing_interaction",
                    "content_interaction",
                    "direct_affect_mass",
                    "creative_affect_mass",
                    "direct_mechanics_mass",
                    "creative_mechanics_mass",
                ]
            ],
            float_digits=4,
        )
    )
    lines.append("")
    lines.append("## Predicted Category Alignment")
    late_alignment = (
        predicted_alignment[predicted_alignment["layer_band"] == "late"]
        .groupby(
            ["run_label", "model_name", "prompt_format", "prefix_label", "condition", "predicted_category"],
            as_index=False,
        )
        .agg(
            mean_predicted_mass=("predicted_mass", "mean"),
            mean_artifact_code_mass=("artifact_code_mass", "mean"),
            mean_predicted_share_of_labeled=("predicted_share_of_labeled", "mean"),
            cases=("case_id", "nunique"),
        )
        .sort_values(["prefix_label", "condition", "mean_predicted_mass"], ascending=[True, True, False])
    )
    lines.append(markdown_table(late_alignment, float_digits=4))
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
