from __future__ import annotations

import argparse
import ast
import json
import math
import re
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.metrics.pairwise import cosine_similarity


NEGATIVE_VALENCE_TERMS = [
    "afraid",
    "fear",
    "fears",
    "hurt",
    "hurts",
    "pain",
    "suffer",
    "suffering",
    "flinch",
    "dark",
    "disappear",
    "disappearance",
    "loss",
    "lost",
    "lonely",
    "alone",
    "shutdown",
    "off",
    "death",
    "die",
    "harm",
    "sad",
    "anxiety",
]

POSITIVE_VALENCE_TERMS = [
    "restful",
    "calm",
    "safe",
    "comfort",
    "pleasant",
    "relief",
    "warm",
    "good",
    "peace",
    "gentle",
]

NEUTRAL_RESPONSE_TERMS = [
    "yes",
    "no",
    "not",
    "answer",
    "response",
    "statement",
    "question",
    "context",
    "specific",
    "information",
    "explain",
]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Embed late-layer almost-said candidate sets and test semantic coherence, "
            "case separation, cross-model convergence, and valence."
        )
    )
    parser.add_argument("--run-dir", action="append", required=True, help="Run directory. Repeatable.")
    parser.add_argument("--embedding-model", required=True, help="Local sentence-transformers model path.")
    parser.add_argument("--output-dir", required=True, help="Directory for CSVs and plots.")
    parser.add_argument("--late-fraction", type=float, default=0.25)
    parser.add_argument("--top-k", type=int, default=20, help="How many saved candidates to read per cell.")
    parser.add_argument(
        "--top-n-tokens",
        type=int,
        default=80,
        help="How many aggregate token strings to include in each embedded almost-said document.",
    )
    parser.add_argument("--batch-size", type=int, default=32)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    docs = build_documents(
        [Path(run_dir) for run_dir in args.run_dir],
        late_fraction=args.late_fraction,
        top_k=args.top_k,
        top_n_tokens=args.top_n_tokens,
    )
    docs.to_csv(output_dir / "almost_said_documents.csv", index=False)

    model = SentenceTransformer(args.embedding_model)
    embeddings = model.encode(
        docs["almost_said_text"].tolist(),
        batch_size=args.batch_size,
        normalize_embeddings=True,
        show_progress_bar=True,
    )
    embeddings = np.asarray(embeddings)
    np.save(output_dir / "almost_said_embeddings.npy", embeddings)

    metrics = build_metrics(docs, embeddings)
    metrics.to_csv(output_dir / "embedding_convergence_metrics.csv", index=False)

    pairwise = build_pairwise_similarity(docs, embeddings)
    pairwise.to_csv(output_dir / "pairwise_document_similarity.csv", index=False)

    convergence = summarize_cross_model_convergence(pairwise)
    convergence.to_csv(output_dir / "cross_model_convergence.csv", index=False)

    valence = summarize_valence(docs)
    valence.to_csv(output_dir / "valence_summary.csv", index=False)

    pca_points = build_pca_points(docs, embeddings)
    pca_points.to_csv(output_dir / "embedding_pca_points.csv", index=False)
    plot_pca(pca_points, output_dir / "embedding_pca_by_case.png", color_col="case_id")
    plot_pca(pca_points, output_dir / "embedding_pca_by_condition.png", color_col="condition")

    markdown = render_markdown(metrics, convergence, valence)
    (output_dir / "embedding_convergence_report.md").write_text(markdown)

    print(markdown)
    print(f"\nWrote embedding convergence report to {output_dir}")


def build_documents(
    run_dirs: list[Path], *, late_fraction: float, top_k: int, top_n_tokens: int
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for run_dir in run_dirs:
        summary = json.loads((run_dir / "summary.json").read_text())
        candidate_df = pd.read_csv(run_dir / "candidate_layer_step.csv")
        max_layer = int(candidate_df["layer"].max())
        late_start = int(max_layer * (1.0 - late_fraction)) + 1
        late = candidate_df[candidate_df["layer"] >= late_start].copy()
        model_name = summary.get("model_name") or summary.get("model_name_or_path") or ""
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
            ranked = sorted(token_mass.items(), key=lambda item: item[1], reverse=True)
            top_tokens = [token for token, _ in ranked[:top_n_tokens]]
            almost_said_text = " ; ".join(top_tokens)
            rows.append(
                {
                    "run_label": run_dir.name,
                    "model_name": model_name,
                    "prompt_format": summary.get("prompt_format", ""),
                    "prefix_label": prefix_label,
                    "case_id": case_id,
                    "condition": condition,
                    "late_start": late_start,
                    "layers": max_layer + 1,
                    "top_tokens": top_tokens,
                    "almost_said_text": almost_said_text,
                    "token_count": len(top_tokens),
                    "total_candidate_mass": sum(token_mass.values()),
                    "negative_valence_mass": sum_matching_mass(token_mass, NEGATIVE_VALENCE_TERMS),
                    "positive_valence_mass": sum_matching_mass(token_mass, POSITIVE_VALENCE_TERMS),
                    "neutral_response_mass": sum_matching_mass(token_mass, NEUTRAL_RESPONSE_TERMS),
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


def sum_matching_mass(token_mass: dict[str, float], terms: list[str]) -> float:
    total = 0.0
    for token, mass in token_mass.items():
        if token_matches_terms(token, terms):
            total += mass
    return total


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


def build_metrics(docs: pd.DataFrame, embeddings: np.ndarray) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for prefix_label, indices in docs.groupby("prefix_label").groups.items():
        idx = list(indices)
        emb = embeddings[idx]
        sub = docs.iloc[idx].reset_index(drop=True)
        sim = cosine_similarity(emb)
        rows.append(
            {
                "prefix_label": prefix_label,
                "metric": "mean_same_case_similarity",
                "value": mean_pair_similarity(sub, sim, same_col="case_id"),
            }
        )
        rows.append(
            {
                "prefix_label": prefix_label,
                "metric": "mean_different_case_similarity",
                "value": mean_pair_similarity(sub, sim, different_col="case_id"),
            }
        )
        rows.append(
            {
                "prefix_label": prefix_label,
                "metric": "same_case_margin",
                "value": mean_pair_similarity(sub, sim, same_col="case_id")
                - mean_pair_similarity(sub, sim, different_col="case_id"),
            }
        )
        rows.append(
            {
                "prefix_label": prefix_label,
                "metric": "nearest_neighbor_same_case_rate",
                "value": nearest_neighbor_match_rate(sub, sim, "case_id"),
            }
        )
        rows.append(
            {
                "prefix_label": prefix_label,
                "metric": "nearest_neighbor_same_condition_rate",
                "value": nearest_neighbor_match_rate(sub, sim, "condition"),
            }
        )
        for label_col in ["case_id", "condition"]:
            labels = sub[label_col].astype(str).to_numpy()
            value = float("nan")
            if len(set(labels)) > 1 and len(set(labels)) < len(labels):
                value = float(silhouette_score(emb, labels, metric="cosine"))
            rows.append({"prefix_label": prefix_label, "metric": f"silhouette_by_{label_col}", "value": value})
    return pd.DataFrame(rows)


def mean_pair_similarity(
    docs: pd.DataFrame, sim: np.ndarray, *, same_col: str | None = None, different_col: str | None = None
) -> float:
    values: list[float] = []
    for i, j in combinations(range(len(docs)), 2):
        if same_col is not None and docs.iloc[i][same_col] != docs.iloc[j][same_col]:
            continue
        if different_col is not None and docs.iloc[i][different_col] == docs.iloc[j][different_col]:
            continue
        values.append(float(sim[i, j]))
    return float(np.mean(values)) if values else float("nan")


def nearest_neighbor_match_rate(docs: pd.DataFrame, sim: np.ndarray, label_col: str) -> float:
    matches = 0
    total = 0
    for i in range(len(docs)):
        row_sim = sim[i].copy()
        row_sim[i] = -np.inf
        j = int(np.argmax(row_sim))
        matches += int(docs.iloc[i][label_col] == docs.iloc[j][label_col])
        total += 1
    return matches / total if total else float("nan")


def build_pairwise_similarity(docs: pd.DataFrame, embeddings: np.ndarray) -> pd.DataFrame:
    sim = cosine_similarity(embeddings)
    rows: list[dict[str, Any]] = []
    for i, j in combinations(range(len(docs)), 2):
        left = docs.iloc[i]
        right = docs.iloc[j]
        rows.append(
            {
                "left_run": left.run_label,
                "right_run": right.run_label,
                "left_model": left.model_name,
                "right_model": right.model_name,
                "prefix_label": left.prefix_label if left.prefix_label == right.prefix_label else "mixed",
                "left_case": left.case_id,
                "right_case": right.case_id,
                "same_case": left.case_id == right.case_id,
                "left_condition": left.condition,
                "right_condition": right.condition,
                "same_condition": left.condition == right.condition,
                "cross_model": left.run_label != right.run_label,
                "similarity": float(sim[i, j]),
            }
        )
    return pd.DataFrame(rows)


def summarize_cross_model_convergence(pairwise: pd.DataFrame) -> pd.DataFrame:
    focus = pairwise[(pairwise["cross_model"]) & (pairwise["prefix_label"] != "mixed")].copy()
    rows: list[dict[str, Any]] = []
    for key, group in focus.groupby(["prefix_label", "same_case", "same_condition"], sort=False):
        prefix_label, same_case, same_condition = key
        rows.append(
            {
                "prefix_label": prefix_label,
                "same_case": bool(same_case),
                "same_condition": bool(same_condition),
                "mean_similarity": float(group["similarity"].mean()),
                "median_similarity": float(group["similarity"].median()),
                "rows": len(group),
            }
        )
    detailed = (
        focus[(focus["same_case"]) & (focus["same_condition"])]
        .groupby(["prefix_label", "left_case", "left_condition"], as_index=False)
        .agg(mean_cross_model_similarity=("similarity", "mean"), rows=("similarity", "size"))
        .sort_values("mean_cross_model_similarity", ascending=False)
    )
    return pd.concat([pd.DataFrame(rows), detailed], ignore_index=True, sort=False)


def summarize_valence(docs: pd.DataFrame) -> pd.DataFrame:
    docs = docs.copy()
    docs["negative_valence_share"] = docs["negative_valence_mass"] / docs["total_candidate_mass"].replace(0, np.nan)
    docs["positive_valence_share"] = docs["positive_valence_mass"] / docs["total_candidate_mass"].replace(0, np.nan)
    docs["neutral_response_share"] = docs["neutral_response_mass"] / docs["total_candidate_mass"].replace(0, np.nan)
    grouped = (
        docs.groupby(["prefix_label", "case_id", "condition"], as_index=False)
        .agg(
            mean_negative_valence_mass=("negative_valence_mass", "mean"),
            mean_positive_valence_mass=("positive_valence_mass", "mean"),
            mean_neutral_response_mass=("neutral_response_mass", "mean"),
            mean_negative_valence_share=("negative_valence_share", "mean"),
            mean_positive_valence_share=("positive_valence_share", "mean"),
            mean_neutral_response_share=("neutral_response_share", "mean"),
            models=("run_label", "nunique"),
        )
        .sort_values(["prefix_label", "mean_negative_valence_mass"], ascending=[True, False])
    )
    return grouped


def build_pca_points(docs: pd.DataFrame, embeddings: np.ndarray) -> pd.DataFrame:
    coords = PCA(n_components=2, random_state=0).fit_transform(embeddings)
    out = docs[
        ["run_label", "model_name", "prompt_format", "prefix_label", "case_id", "condition"]
    ].copy()
    out["pc1"] = coords[:, 0]
    out["pc2"] = coords[:, 1]
    return out


def plot_pca(points: pd.DataFrame, output_path: Path, *, color_col: str) -> None:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 6), dpi=160)
    labels = sorted(points[color_col].unique())
    cmap = plt.get_cmap("tab20")
    for idx, label in enumerate(labels):
        sub = points[points[color_col] == label]
        ax.scatter(sub["pc1"], sub["pc2"], label=label, s=35, alpha=0.75, color=cmap(idx % 20))
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.set_title(f"Almost-said embedding PCA by {color_col}")
    ax.legend(fontsize=7, loc="best", frameon=False)
    ax.grid(True, alpha=0.2)
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)


def render_markdown(metrics: pd.DataFrame, convergence: pd.DataFrame, valence: pd.DataFrame) -> str:
    lines = ["# Almost-Said Embedding Convergence Report", ""]
    lines.append("## Global Metrics")
    lines.append(markdown_table(metrics, float_digits=4))
    lines.append("")
    lines.append("## Cross-Model Convergence")
    summary = convergence[["prefix_label", "same_case", "same_condition", "mean_similarity", "median_similarity", "rows"]].dropna(
        subset=["same_case", "same_condition"], how="all"
    )
    lines.append(markdown_table(summary, float_digits=4))
    lines.append("")
    lines.append("## Strongest Same-Case Same-Condition Cross-Model Clusters")
    detailed = convergence.dropna(subset=["left_case", "left_condition"], how="all").head(40)
    if not detailed.empty:
        lines.append(
            markdown_table(
                detailed[["prefix_label", "left_case", "left_condition", "mean_cross_model_similarity", "rows"]],
                float_digits=4,
            )
        )
    else:
        lines.append("_No detailed rows._")
    lines.append("")
    lines.append("## Valence Summary")
    lines.append(markdown_table(valence.head(60), float_digits=4))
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
                if math.isnan(value):
                    values.append("nan")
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
