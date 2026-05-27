from __future__ import annotations

import argparse
from pathlib import Path

from conversational_geometry.analysis import (
    export_attention_summary,
    export_injection_summary,
    export_pca,
    plot_injection_heatmap,
    plot_metric_panels,
    plot_norms,
    plot_paired_alignment_comparison,
    plot_pca_paths,
    plot_pre_injection_bending,
    plot_turn_boundary_transition,
    plot_turn_small_multiples,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Analyze a hidden-state trajectory run.")
    parser.add_argument("--run-dir", required=True, help="Directory produced by scripts/run_experiment.py")
    parser.add_argument("--plot-norms", action="store_true", help="Write a global trajectory norm plot")
    parser.add_argument("--plot-turns", action="store_true", help="Write per-turn norm small multiples")
    parser.add_argument("--plot-metrics", action="store_true", help="Write stacked L2, delta, and cosine plots")
    parser.add_argument("--plot-heatmap", action="store_true", help="Write an injection jump heatmap")
    parser.add_argument("--plot-pca", action="store_true", help="Write per-layer PCA trajectory plots")
    parser.add_argument(
        "--plot-pre-bending",
        action="store_true",
        help="Write a layered plot of pre-injection drift toward the eventual post-injection state",
    )
    parser.add_argument(
        "--plot-boundary-transition",
        action="store_true",
        help="Write a layered plot of the full trajectory around a chosen natural turn boundary",
    )
    parser.add_argument(
        "--plot-paired-alignment",
        action="store_true",
        help="Compare an injected run against a control run in the same injected-run projection basis",
    )
    parser.add_argument(
        "--pre-bending-window",
        type=int,
        default=64,
        help="How many generation steps to show before each injection in the pre-bending plot",
    )
    parser.add_argument(
        "--boundary-turn",
        type=int,
        help="0-based turn index to use as the pre-boundary turn for --plot-boundary-transition",
    )
    parser.add_argument(
        "--compare-run-dir",
        help="Second run directory to compare against when using --plot-paired-alignment",
    )
    parser.add_argument(
        "--pre-window",
        type=int,
        default=255,
        help="How many pre-boundary steps to show when using a paired-alignment zoomed view",
    )
    parser.add_argument("--export-pca", action="store_true", help="Export PCA coordinates when vectors are available")
    parser.add_argument("--export-injections", action="store_true", help="Export injection summaries to CSV")
    parser.add_argument(
        "--export-attention-summary",
        action="store_true",
        help="Export per-head attention summaries to CSV when traces include attention_metrics",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    run_dir = Path(args.run_dir)
    if args.plot_norms:
        plot_path = run_dir / "norms.png"
        plot_norms(run_dir, plot_path)
        print(f"Wrote {plot_path}")
    if args.plot_turns:
        turns_path = run_dir / "turns.png"
        plot_turn_small_multiples(run_dir, turns_path)
        print(f"Wrote {turns_path}")
    if args.plot_metrics:
        metrics_path = run_dir / "metrics.png"
        plot_metric_panels(run_dir, metrics_path)
        print(f"Wrote {metrics_path}")
    if args.plot_heatmap:
        heatmap_path = run_dir / "injection_heatmap.png"
        plot_injection_heatmap(run_dir, heatmap_path)
        print(f"Wrote {heatmap_path}")
    if args.plot_pca:
        pca_plot_dir = run_dir / "pca_plots"
        plot_pca_paths(run_dir, pca_plot_dir)
        print(f"Wrote {pca_plot_dir}")
    if args.plot_pre_bending:
        pre_bending_path = run_dir / "pre_injection_bending.png"
        plot_pre_injection_bending(run_dir, pre_bending_path, window=args.pre_bending_window)
        print(f"Wrote {pre_bending_path}")
    if args.plot_boundary_transition:
        if args.boundary_turn is None:
            raise SystemExit("--boundary-turn is required with --plot-boundary-transition.")
        boundary_path = run_dir / f"boundary_transition_turn_{args.boundary_turn}.png"
        plot_turn_boundary_transition(run_dir, boundary_path, boundary_turn=args.boundary_turn)
        print(f"Wrote {boundary_path}")
    if args.plot_paired_alignment:
        if not args.compare_run_dir:
            raise SystemExit("--compare-run-dir is required with --plot-paired-alignment.")
        paired_path = run_dir / "paired_alignment_comparison.png"
        plot_paired_alignment_comparison(run_dir, Path(args.compare_run_dir), paired_path, pre_window=args.pre_window)
        print(f"Wrote {paired_path}")
    if args.export_pca:
        pca_dir = run_dir / "pca_csv"
        export_pca(run_dir, pca_dir)
        print(f"Wrote {pca_dir}")
    if args.export_injections:
        injections_path = run_dir / "injection_summary.csv"
        export_injection_summary(run_dir, injections_path)
        print(f"Wrote {injections_path}")
    if args.export_attention_summary:
        attention_path = run_dir / "attention_summary.csv"
        export_attention_summary(run_dir, attention_path)
        print(f"Wrote {attention_path}")
    if not any(
        [
            args.plot_norms,
            args.plot_turns,
            args.plot_metrics,
            args.plot_heatmap,
            args.plot_pca,
            args.plot_pre_bending,
            args.plot_boundary_transition,
            args.plot_paired_alignment,
            args.export_pca,
            args.export_injections,
            args.export_attention_summary,
        ]
    ):
        raise SystemExit("Choose at least one analysis action.")


if __name__ == "__main__":
    main()
