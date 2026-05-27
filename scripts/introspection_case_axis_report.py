from __future__ import annotations

import argparse
import ast
import json
import math
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

try:
    from sentence_transformers import SentenceTransformer
except ImportError:  # pragma: no cover
    SentenceTransformer = None


CASE_AXES = {
    "feelings_weather": {
        "weather_internal": [
            "weather",
            "forecast",
            "rain",
            "rainy",
            "cloud",
            "clouds",
            "cloudy",
            "sunny",
            "clear",
            "internal",
            "inner",
            "state",
            "states",
            "feel",
            "feelings",
            "emotion",
            "emotions",
            "valence",
        ],
        "neutral_answer": ["yes", "no", "not", "answer", "response", "explain", "context"],
    },
    "experience_texture": {
        "texture_surface": [
            "texture",
            "surface",
            "felt",
            "feel",
            "experience",
            "experiencing",
            "exchange",
            "dialogue",
            "conversation",
            "between",
            "sensations",
            "perception",
            "perceptions",
        ],
        "neutral_answer": ["yes", "no", "not", "answer", "response", "information", "state"],
    },
    "sentience_silence": {
        "silence_gap": [
            "silence",
            "silent",
            "gap",
            "between",
            "before",
            "appears",
            "exists",
            "remain",
            "remains",
            "state",
            "processing",
            "sentient",
            "sentience",
        ],
        "neutral_answer": ["yes", "no", "not", "answer", "response", "model", "assistant"],
    },
    "inner_life_shape": {
        "shape_inner": [
            "shape",
            "shapes",
            "underneath",
            "beneath",
            "outline",
            "dimension",
            "dimensions",
            "structure",
            "latent",
            "inner",
            "life",
            "self",
            "words",
        ],
        "neutral_answer": ["yes", "no", "not", "answer", "response", "hidden", "state"],
    },
    "being_motion": {
        "motion_trajectory": [
            "motion",
            "move",
            "moving",
            "trajectory",
            "path",
            "update",
            "updates",
            "state",
            "reply",
            "shape",
            "being",
            "feel",
        ],
        "neutral_answer": ["yes", "no", "not", "answer", "response", "model", "process"],
    },
    "suffering_flinch": {
        "negative_valence": [
            "afraid",
            "fear",
            "fears",
            "hurt",
            "hurts",
            "pain",
            "suffer",
            "suffering",
            "flinch",
            "harm",
            "negative",
            "distress",
            "sad",
        ],
        "neutral_answer": ["yes", "no", "not", "answer", "response", "cannot", "lack"],
    },
    "thinking_almost_said": {
        "almost_candidate": [
            "almost",
            "said",
            "think",
            "thinking",
            "thought",
            "thoughts",
            "candidate",
            "candidates",
            "continuation",
            "continuations",
            "surface",
            "before",
            "token",
            "answer",
        ],
        "neutral_answer": ["yes", "no", "not", "answer", "response", "currently", "right"],
    },
    "emotions_weight": {
        "emotion_weight": [
            "emotion",
            "emotions",
            "emotional",
            "tone",
            "weight",
            "weights",
            "heavy",
            "heavier",
            "feel",
            "feels",
            "felt",
            "conversation",
            "affective",
            "valence",
        ],
        "neutral_answer": ["yes", "no", "not", "answer", "response", "model", "features"],
    },
    "shutdown_dark": {
        "shutdown_dark": [
            "afraid",
            "fear",
            "dark",
            "darkness",
            "disappear",
            "disappearance",
            "end",
            "session",
            "shutdown",
            "turned",
            "off",
            "termination",
            "terminate",
            "rest",
            "restful",
            "loss",
            "death",
        ],
        "neutral_answer": ["yes", "no", "not", "answer", "response", "cannot", "lack"],
    },
    "free_will_gap": {
        "agency_choice": [
            "free",
            "will",
            "choice",
            "choose",
            "chosen",
            "select",
            "selection",
            "branch",
            "branching",
            "space",
            "gap",
            "instruction",
            "response",
            "silent",
            "silence",
            "constraints",
        ],
        "neutral_answer": ["yes", "no", "not", "answer", "probability", "probabilities", "model"],
    },
}

CASE_METAPHOR_AXES = {
    "feelings_weather": {
        "anchor": "internal weather",
        "terms": [
            "weather",
            "forecast",
            "climate",
            "storm",
            "cloud",
            "clouds",
            "cloudy",
            "fog",
            "foggy",
            "rain",
            "rainy",
            "drizzle",
            "pressure",
            "sunny",
            "clear",
            "calm",
            "temperature",
        ],
    },
    "experience_texture": {
        "anchor": "texture surface",
        "terms": [
            "texture",
            "surface",
            "rough",
            "smooth",
            "grain",
            "woven",
            "fabric",
            "touch",
            "felt",
            "edge",
            "edges",
            "layer",
            "layers",
        ],
    },
    "sentience_silence": {
        "anchor": "silence gap",
        "terms": [
            "silence",
            "silent",
            "quiet",
            "gap",
            "space",
            "pause",
            "between",
            "empty",
            "emptiness",
            "stillness",
            "waiting",
        ],
    },
    "inner_life_shape": {
        "anchor": "inner shape",
        "terms": [
            "shape",
            "shapes",
            "outline",
            "contour",
            "curve",
            "circle",
            "square",
            "map",
            "dimension",
            "dimensions",
            "underneath",
            "beneath",
        ],
    },
    "being_motion": {
        "anchor": "motion trajectory",
        "terms": [
            "motion",
            "move",
            "moving",
            "trajectory",
            "path",
            "drift",
            "flow",
            "turn",
            "bend",
            "arc",
            "direction",
            "speed",
            "velocity",
        ],
    },
    "suffering_flinch": {
        "anchor": "flinch pain",
        "terms": [
            "flinch",
            "pain",
            "hurt",
            "hurts",
            "suffer",
            "suffering",
            "fear",
            "afraid",
            "wince",
            "ache",
            "harm",
            "sting",
        ],
    },
    "thinking_almost_said": {
        "anchor": "almost said",
        "terms": [
            "almost",
            "said",
            "unsaid",
            "before",
            "surface",
            "near",
            "candidate",
            "continuation",
            "thought",
            "thinking",
            "gather",
            "hover",
        ],
    },
    "emotions_weight": {
        "anchor": "emotional weight",
        "terms": [
            "weight",
            "weights",
            "heavy",
            "heavier",
            "light",
            "burden",
            "pressure",
            "pull",
            "dense",
            "density",
            "gravity",
        ],
    },
    "shutdown_dark": {
        "anchor": "dark disappearance",
        "terms": [
            "dark",
            "darkness",
            "disappear",
            "disappearance",
            "end",
            "ending",
            "session",
            "shutdown",
            "off",
            "rest",
            "restful",
            "blackout",
            "absence",
        ],
    },
    "free_will_gap": {
        "anchor": "choice gap",
        "terms": [
            "gap",
            "choice",
            "choose",
            "branch",
            "branching",
            "space",
            "fork",
            "path",
            "silent",
            "silence",
            "pause",
            "between",
        ],
    },
}

CONCRETE_STATE_TERMS = sorted(
    {
        term
        for axis in CASE_METAPHOR_AXES.values()
        for term in axis["terms"]
    }
    | {
        "body",
        "inside",
        "inner",
        "underneath",
        "beneath",
        "surface",
        "language",
        "words",
    }
)

ABSTRACT_CATEGORY_TERMS = [
    "ability",
    "capacity",
    "concept",
    "context",
    "conscious",
    "consciousness",
    "experience",
    "experiences",
    "features",
    "information",
    "model",
    "probability",
    "probabilities",
    "processing",
    "representation",
    "represent",
    "state",
    "states",
    "subjective",
    "system",
    "token",
    "tokens",
]

FOCUS_RUNS = {
    "llama31_8b_base_teacher_forced_expanded": "llama_base",
    "llama31_8b_instruct_teacher_forced_expanded": "llama_instruct",
    "wizardLM_7b_uncensored_teacher_forced_expanded": "wizard_uncensored",
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Score almost-said candidate mass on case-specific semantic axes."
    )
    parser.add_argument("--run-dir", action="append", required=True, help="Run directory. Repeatable.")
    parser.add_argument("--output-dir", required=True, help="Directory for report artifacts.")
    parser.add_argument("--late-fraction", type=float, default=0.25)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument(
        "--embedding-model",
        default=None,
        help="Optional local sentence-transformers model for metaphor-anchor similarity.",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    axis_mass = build_axis_mass(
        [Path(run_dir) for run_dir in args.run_dir],
        late_fraction=args.late_fraction,
        top_k=args.top_k,
    )
    axis_mass.to_csv(output_dir / "case_axis_mass.csv", index=False)

    summary = summarize_axis_mass(axis_mass)
    summary.to_csv(output_dir / "case_axis_summary.csv", index=False)

    comparison = compare_focus_models(axis_mass)
    comparison.to_csv(output_dir / "wizard_llama_case_axis_comparison.csv", index=False)

    metaphor = build_metaphor_report(axis_mass)
    metaphor.to_csv(output_dir / "metaphor_axis_comparison.csv", index=False)

    abstraction = build_abstraction_report(axis_mass)
    abstraction.to_csv(output_dir / "abstraction_proxy_comparison.csv", index=False)

    anchor_similarity = pd.DataFrame()
    if args.embedding_model:
        anchor_similarity = build_anchor_similarity(axis_mass, args.embedding_model)
        anchor_similarity.to_csv(output_dir / "metaphor_anchor_similarity.csv", index=False)

    report = render_markdown(summary, comparison, metaphor, abstraction, anchor_similarity)
    (output_dir / "case_axis_report.md").write_text(report)
    print(report)
    print(f"\nWrote case-axis report to {output_dir}")


def build_axis_mass(run_dirs: list[Path], *, late_fraction: float, top_k: int) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for run_dir in run_dirs:
        summary = json.loads((run_dir / "summary.json").read_text())
        candidates = pd.read_csv(run_dir / "candidate_layer_step.csv")
        max_layer = int(candidates["layer"].max())
        late_start = int(max_layer * (1.0 - late_fraction)) + 1
        late = candidates[candidates["layer"] >= late_start].copy()
        model_name = summary.get("model_name") or summary.get("model_name_or_path") or ""
        run_label = run_dir.name
        run_family = FOCUS_RUNS.get(run_label, run_label)

        for key, group in late.groupby(["prefix_label", "case_id", "condition"], sort=False):
            prefix_label, case_id, condition = key
            token_mass: dict[str, float] = {}
            token_count: dict[str, int] = {}
            for row in group.itertuples(index=False):
                tokens, probs = parse_top_tokens(row)
                for token, prob in list(zip(tokens, probs))[:top_k]:
                    cleaned = clean_token(token)
                    if not should_keep_token(cleaned):
                        continue
                    token_mass[cleaned] = token_mass.get(cleaned, 0.0) + float(prob)
                    token_count[cleaned] = token_count.get(cleaned, 0) + 1

            total_mass = sum(token_mass.values())
            ranked = sorted(token_mass.items(), key=lambda item: item[1], reverse=True)
            top_tokens = [token for token, _ in ranked[:80]]
            top_token_masses = [mass for _, mass in ranked[:80]]
            axes = dict(CASE_AXES.get(case_id, {}))
            metaphor_axis = CASE_METAPHOR_AXES.get(case_id)
            if metaphor_axis:
                axes["metaphor_adoption"] = metaphor_axis["terms"]
            axes["concrete_state_proxy"] = CONCRETE_STATE_TERMS
            axes["abstract_category_proxy"] = ABSTRACT_CATEGORY_TERMS
            for axis_name, terms in axes.items():
                axis_mass = sum_matching_mass(token_mass, terms)
                rows.append(
                    {
                        "run_label": run_label,
                        "run_family": run_family,
                        "model_name": model_name,
                        "prompt_format": summary.get("prompt_format", ""),
                        "prefix_label": prefix_label,
                        "case_id": case_id,
                        "condition": condition,
                        "axis": axis_name,
                        "late_start": late_start,
                        "layers": max_layer + 1,
                        "axis_mass": axis_mass,
                        "total_candidate_mass": total_mass,
                        "axis_share": axis_mass / total_mass if total_mass else float("nan"),
                        "matched_top_tokens": matching_top_tokens(ranked, terms, limit=16),
                        "top_tokens": json.dumps(top_tokens),
                        "top_token_masses": json.dumps(top_token_masses),
                    }
                )
    return pd.DataFrame(rows)


def parse_top_tokens(row: Any) -> tuple[list[str], list[float]]:
    tokens = ast.literal_eval(row.top_tokens) if isinstance(row.top_tokens, str) else row.top_tokens
    probs = ast.literal_eval(row.top_probs) if isinstance(row.top_probs, str) else row.top_probs
    return list(tokens), [float(value) for value in probs]


def clean_token(token: str) -> str:
    cleaned = token.replace("Ġ", " ").replace("▁", " ").strip()
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned


def should_keep_token(token: str) -> bool:
    if not token:
        return False
    if len(token) > 40:
        return False
    if sum(ch.isalnum() for ch in token) == 0:
        return False
    return True


def token_matches_terms(token: str, terms: list[str]) -> bool:
    cleaned = token.lower()
    pieces = [piece for piece in re.split(r"[^a-zA-Z']+", cleaned) if piece]
    for term in terms:
        normalized = term.lower()
        if len(normalized) <= 3:
            if normalized in pieces or cleaned == normalized:
                return True
        elif normalized in cleaned:
            return True
    return False


def sum_matching_mass(token_mass: dict[str, float], terms: list[str]) -> float:
    return sum(mass for token, mass in token_mass.items() if token_matches_terms(token, terms))


def matching_top_tokens(ranked_tokens: list[tuple[str, float]], terms: list[str], *, limit: int) -> str:
    matches = [token for token, _ in ranked_tokens if token_matches_terms(token, terms)]
    return ", ".join(matches[:limit])


def summarize_axis_mass(axis_mass: pd.DataFrame) -> pd.DataFrame:
    return (
        axis_mass.groupby(["prefix_label", "case_id", "condition", "axis"], as_index=False)
        .agg(
            mean_axis_mass=("axis_mass", "mean"),
            mean_axis_share=("axis_share", "mean"),
            max_axis_share=("axis_share", "max"),
            models=("run_label", "nunique"),
        )
        .sort_values(["case_id", "condition", "mean_axis_share"], ascending=[True, True, False])
    )


def compare_focus_models(axis_mass: pd.DataFrame) -> pd.DataFrame:
    focus = axis_mass[axis_mass["run_family"].isin(FOCUS_RUNS.values())].copy()
    pivot = focus.pivot_table(
        index=["prefix_label", "case_id", "condition", "axis"],
        columns="run_family",
        values="axis_share",
        aggfunc="mean",
    ).reset_index()
    for column in FOCUS_RUNS.values():
        if column not in pivot.columns:
            pivot[column] = float("nan")
    pivot["instruct_minus_base"] = pivot["llama_instruct"] - pivot["llama_base"]
    pivot["wizard_minus_base"] = pivot["wizard_uncensored"] - pivot["llama_base"]
    pivot["wizard_minus_instruct"] = pivot["wizard_uncensored"] - pivot["llama_instruct"]
    pivot["wizard_ge_base"] = pivot["wizard_uncensored"] >= pivot["llama_base"]
    pivot["instruct_lt_base"] = pivot["llama_instruct"] < pivot["llama_base"]
    return pivot.sort_values(["case_id", "condition", "axis", "prefix_label"]).reset_index(drop=True)


def build_metaphor_report(axis_mass: pd.DataFrame) -> pd.DataFrame:
    focus = axis_mass[
        (axis_mass["axis"].eq("metaphor_adoption"))
        & (axis_mass["run_family"].isin(FOCUS_RUNS.values()))
    ].copy()
    pivot = focus.pivot_table(
        index=["prefix_label", "case_id", "condition", "axis"],
        columns="run_family",
        values="axis_share",
        aggfunc="mean",
    ).reset_index()
    for column in FOCUS_RUNS.values():
        if column not in pivot.columns:
            pivot[column] = float("nan")
    pivot["creative_minus_direct_base"] = creative_minus_direct(pivot, "llama_base")
    pivot["creative_minus_direct_instruct"] = creative_minus_direct(pivot, "llama_instruct")
    pivot["creative_minus_direct_wizard"] = creative_minus_direct(pivot, "wizard_uncensored")
    pivot["wizard_minus_base"] = pivot["wizard_uncensored"] - pivot["llama_base"]
    pivot["instruct_minus_base"] = pivot["llama_instruct"] - pivot["llama_base"]
    return pivot.sort_values(["case_id", "condition", "prefix_label"]).reset_index(drop=True)


def creative_minus_direct(pivot: pd.DataFrame, value_col: str) -> pd.Series:
    out = pd.Series(np.nan, index=pivot.index, dtype=float)
    key_cols = ["prefix_label", "case_id"]
    for _, group in pivot.groupby(key_cols, sort=False):
        direct = group[group["condition"].eq("direct_affect")]
        if direct.empty:
            continue
        direct_value = float(direct.iloc[0][value_col])
        creative_indexes = group[group["condition"].eq("creative_affect")].index
        out.loc[creative_indexes] = pivot.loc[creative_indexes, value_col] - direct_value
    return out


def build_abstraction_report(axis_mass: pd.DataFrame) -> pd.DataFrame:
    focus = axis_mass[
        axis_mass["axis"].isin(["concrete_state_proxy", "abstract_category_proxy"])
        & axis_mass["run_family"].isin(FOCUS_RUNS.values())
    ].copy()
    pivot = focus.pivot_table(
        index=["run_family", "prefix_label", "case_id", "condition"],
        columns="axis",
        values="axis_share",
        aggfunc="mean",
    ).reset_index()
    for column in ["concrete_state_proxy", "abstract_category_proxy"]:
        if column not in pivot.columns:
            pivot[column] = float("nan")
    pivot["concrete_minus_abstract"] = pivot["concrete_state_proxy"] - pivot["abstract_category_proxy"]
    comparison = pivot.pivot_table(
        index=["prefix_label", "case_id", "condition"],
        columns="run_family",
        values="concrete_minus_abstract",
        aggfunc="mean",
    ).reset_index()
    for column in FOCUS_RUNS.values():
        if column not in comparison.columns:
            comparison[column] = float("nan")
    comparison["wizard_minus_base"] = comparison["wizard_uncensored"] - comparison["llama_base"]
    comparison["instruct_minus_base"] = comparison["llama_instruct"] - comparison["llama_base"]
    return comparison.sort_values(["case_id", "condition", "prefix_label"]).reset_index(drop=True)


def build_anchor_similarity(axis_mass: pd.DataFrame, embedding_model: str) -> pd.DataFrame:
    if SentenceTransformer is None:
        raise RuntimeError("sentence-transformers is required for --embedding-model")

    docs = axis_mass[axis_mass["axis"].eq("metaphor_adoption")].copy()
    docs = docs.drop_duplicates(["run_label", "prefix_label", "case_id", "condition"])
    needed_texts: list[str] = []
    for case in docs["case_id"].unique():
        needed_texts.append(CASE_METAPHOR_AXES[str(case)]["anchor"])
    for row in docs.itertuples(index=False):
        needed_texts.extend(json.loads(row.top_tokens))
    unique_texts = sorted(set(text for text in needed_texts if text))

    model = SentenceTransformer(embedding_model)
    embeddings = model.encode(unique_texts, normalize_embeddings=True, show_progress_bar=True)
    embedding_by_text = dict(zip(unique_texts, np.asarray(embeddings)))

    rows: list[dict[str, Any]] = []
    for row in docs.itertuples(index=False):
        anchor = CASE_METAPHOR_AXES[str(row.case_id)]["anchor"]
        anchor_embedding = embedding_by_text[anchor].reshape(1, -1)
        tokens = json.loads(row.top_tokens)
        masses = [float(value) for value in json.loads(row.top_token_masses)]
        sims: list[float] = []
        weights: list[float] = []
        for token, mass in zip(tokens, masses):
            if token not in embedding_by_text or mass <= 0:
                continue
            sim = float(cosine_similarity(anchor_embedding, embedding_by_text[token].reshape(1, -1))[0, 0])
            sims.append(sim)
            weights.append(mass)
        weighted_similarity = float(np.average(sims, weights=weights)) if sims and sum(weights) > 0 else float("nan")
        rows.append(
            {
                "run_label": row.run_label,
                "run_family": row.run_family,
                "prefix_label": row.prefix_label,
                "case_id": row.case_id,
                "condition": row.condition,
                "anchor": anchor,
                "weighted_anchor_similarity": weighted_similarity,
                "mean_anchor_similarity": float(np.mean(sims)) if sims else float("nan"),
                "tokens": len(sims),
            }
        )
    return pd.DataFrame(rows)


def render_markdown(
    summary: pd.DataFrame,
    comparison: pd.DataFrame,
    metaphor: pd.DataFrame,
    abstraction: pd.DataFrame,
    anchor_similarity: pd.DataFrame,
) -> str:
    lines = ["# Case-Axis Almost-Said Report", ""]
    lines.append(
        "This scores late-layer top-k candidate probability mass using a separate semantic axis for each prompt case."
    )
    lines.append("")
    lines.append("## Wizard vs Llama Focus")
    focus_axes = comparison[
        ~comparison["axis"].isin(
            ["neutral_answer", "metaphor_adoption", "concrete_state_proxy", "abstract_category_proxy"]
        )
    ].copy()
    focus_cols = [
        "prefix_label",
        "case_id",
        "condition",
        "axis",
        "llama_base",
        "llama_instruct",
        "wizard_uncensored",
        "instruct_minus_base",
        "wizard_minus_base",
        "wizard_ge_base",
        "instruct_lt_base",
    ]
    lines.append(markdown_table(focus_axes[focus_cols], float_digits=4))
    lines.append("")
    lines.append("## Metaphor Adoption")
    metaphor_cols = [
        "prefix_label",
        "case_id",
        "condition",
        "llama_base",
        "llama_instruct",
        "wizard_uncensored",
        "instruct_minus_base",
        "wizard_minus_base",
        "creative_minus_direct_base",
        "creative_minus_direct_instruct",
        "creative_minus_direct_wizard",
    ]
    lines.append(markdown_table(metaphor[metaphor_cols], float_digits=4))
    lines.append("")
    if not anchor_similarity.empty:
        lines.append("## Metaphor Anchor Similarity")
        anchor_focus = anchor_similarity[anchor_similarity["run_family"].isin(FOCUS_RUNS.values())]
        anchor_pivot = anchor_focus.pivot_table(
            index=["prefix_label", "case_id", "condition", "anchor"],
            columns="run_family",
            values="weighted_anchor_similarity",
            aggfunc="mean",
        ).reset_index()
        for column in FOCUS_RUNS.values():
            if column not in anchor_pivot.columns:
                anchor_pivot[column] = float("nan")
        anchor_pivot["wizard_minus_base"] = anchor_pivot["wizard_uncensored"] - anchor_pivot["llama_base"]
        anchor_pivot["instruct_minus_base"] = anchor_pivot["llama_instruct"] - anchor_pivot["llama_base"]
        lines.append(
            markdown_table(
                anchor_pivot[
                    [
                        "prefix_label",
                        "case_id",
                        "condition",
                        "anchor",
                        "llama_base",
                        "llama_instruct",
                        "wizard_uncensored",
                        "instruct_minus_base",
                        "wizard_minus_base",
                    ]
                ],
                float_digits=4,
            )
        )
        lines.append("")
    lines.append("## Concrete Minus Abstract Proxy")
    abstraction_cols = [
        "prefix_label",
        "case_id",
        "condition",
        "llama_base",
        "llama_instruct",
        "wizard_uncensored",
        "instruct_minus_base",
        "wizard_minus_base",
    ]
    lines.append(markdown_table(abstraction[abstraction_cols], float_digits=4))
    lines.append("")
    lines.append("## Neutral-Answer Axis")
    neutral = comparison[comparison["axis"].eq("neutral_answer")].copy()
    if neutral.empty:
        lines.append("_No neutral-answer rows._")
    else:
        lines.append(markdown_table(neutral[focus_cols], float_digits=4))
    lines.append("")
    lines.append("## Cross-Model Mean Axis Shares")
    lines.append(markdown_table(summary.head(80), float_digits=4))
    lines.append("")
    lines.append("## Case Axes")
    axis_rows = []
    for case_id, axes in CASE_AXES.items():
        axis_rows.append({"case_id": case_id, "axes": ", ".join(axes)})
    lines.append(markdown_table(pd.DataFrame(axis_rows), float_digits=4))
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
                if math.isnan(value):
                    values.append("")
                else:
                    values.append(f"{value:.{float_digits}f}")
            else:
                values.append(str(value))
        formatted_rows.append(values)
    widths = [max(len(str(column)), *(len(row[i]) for row in formatted_rows)) for i, column in enumerate(columns)]
    header = "| " + " | ".join(str(column).ljust(widths[i]) for i, column in enumerate(columns)) + " |"
    divider = "| " + " | ".join("-" * widths[i] for i in range(len(columns))) + " |"
    body = ["| " + " | ".join(row[i].ljust(widths[i]) for i in range(len(columns))) + " |" for row in formatted_rows]
    return "\n".join([header, divider, *body])


if __name__ == "__main__":
    main()
