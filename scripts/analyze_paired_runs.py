from __future__ import annotations

import argparse
from pathlib import Path

from conversational_geometry.analysis import (
    export_paired_attention_differences,
    export_paired_anchor_variance_summary,
    export_paired_endpoint_anchor_distances,
    export_preboundary_divergence_summary,
    export_paired_turn_umap,
    plot_paired_alignment_average,
    plot_paired_alignment_average_zoom,
    plot_paired_turn_umap_3d_html,
    plot_paired_turn_umap_condition_labels,
    plot_paired_turn_umap,
    plot_preboundary_distance_over_time,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Average paired injected/control interactive runs.")
    parser.add_argument("--pair-manifest", required=True, help="Path to a JSON list of injected/control run pairs")
    parser.add_argument("--output", required=True, help="Where to write the averaged paired-alignment plot")
    parser.add_argument(
        "--zoom-pre",
        action="store_true",
        help="Zoom to the pre-boundary region plus the anchor point",
    )
    parser.add_argument(
        "--pre-window",
        type=int,
        default=255,
        help="How many pre-boundary steps to show when using --zoom-pre",
    )
    parser.add_argument(
        "--plot-preboundary-distance",
        action="store_true",
        help="Write a pre-boundary injected-vs-control distance-over-time plot",
    )
    parser.add_argument(
        "--export-divergence-summary",
        action="store_true",
        help="Export earliest-divergence summary by pair and layer as CSV",
    )
    parser.add_argument(
        "--export-anchor-variance",
        action="store_true",
        help="Export raw post-injection anchor variance statistics and per-anchor distances",
    )
    parser.add_argument(
        "--export-endpoint-anchor-distances",
        action="store_true",
        help="Export raw turn-endpoint to anchor L2 and cosine distances for each session",
    )
    parser.add_argument(
        "--export-attention-differences",
        action="store_true",
        help="Export per-head attention-summary differences between the paired runs",
    )
    parser.add_argument(
        "--plot-turn-umap",
        action="store_true",
        help="Build control-vs-injection UMAP views from turn endpoints across the manifest",
    )
    parser.add_argument(
        "--umap-layer",
        type=int,
        help="Layer to use for the paired turn UMAP. Defaults to the highest captured layer shared by the runs.",
    )
    parser.add_argument(
        "--include-post-injection-turns",
        action="store_true",
        help="Extend paired turn UMAP and endpoint exports to include post-anchor injected/control continuation turns",
    )
    parser.add_argument(
        "--umap-neighbors",
        type=int,
        default=10,
        help="Requested UMAP neighbor count before it is clipped to the number of available points",
    )
    parser.add_argument(
        "--umap-min-dist",
        type=float,
        default=0.2,
        help="UMAP min_dist value controlling how tightly points can pack together",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    output_path = Path(args.output)
    if args.plot_turn_umap:
        condition_plot_path = output_path.with_name(f"{output_path.stem}_by_condition{output_path.suffix}")
        labeled_plot_path = output_path.with_name(f"{output_path.stem}_condition_turn_labels{output_path.suffix}")
        turn_plot_path = output_path.with_name(f"{output_path.stem}_by_turn{output_path.suffix}")
        html_plot_path = output_path.with_name(f"{output_path.stem}_interactive_3d.html")
        csv_path = output_path.with_name(f"{output_path.stem}_coords.csv")
        plot_paired_turn_umap(
            Path(args.pair_manifest),
            condition_plot_path,
            color_by="condition",
            layer=args.umap_layer,
            include_post_injection_turns=args.include_post_injection_turns,
            n_neighbors=args.umap_neighbors,
            min_dist=args.umap_min_dist,
        )
        plot_paired_turn_umap_condition_labels(
            Path(args.pair_manifest),
            labeled_plot_path,
            layer=args.umap_layer,
            include_post_injection_turns=args.include_post_injection_turns,
            n_neighbors=args.umap_neighbors,
            min_dist=args.umap_min_dist,
        )
        plot_paired_turn_umap(
            Path(args.pair_manifest),
            turn_plot_path,
            color_by="turn",
            layer=args.umap_layer,
            include_post_injection_turns=args.include_post_injection_turns,
            n_neighbors=args.umap_neighbors,
            min_dist=args.umap_min_dist,
        )
        plot_paired_turn_umap_3d_html(
            Path(args.pair_manifest),
            html_plot_path,
            layer=args.umap_layer,
            include_post_injection_turns=args.include_post_injection_turns,
            n_neighbors=args.umap_neighbors,
            min_dist=args.umap_min_dist,
        )
        export_paired_turn_umap(
            Path(args.pair_manifest),
            csv_path,
            layer=args.umap_layer,
            include_post_injection_turns=args.include_post_injection_turns,
            n_neighbors=args.umap_neighbors,
            min_dist=args.umap_min_dist,
        )
        print(f"Wrote {condition_plot_path}")
        print(f"Wrote {labeled_plot_path}")
        print(f"Wrote {turn_plot_path}")
        print(f"Wrote {html_plot_path}")
        print(f"Wrote {csv_path}")
    elif args.export_anchor_variance:
        export_paired_anchor_variance_summary(
            Path(args.pair_manifest),
            output_path,
            layer=args.umap_layer,
        )
        detail_path = output_path.with_name(f"{output_path.stem}_per_anchor{output_path.suffix}")
        print(f"Wrote {output_path}")
        print(f"Wrote {detail_path}")
    elif args.export_endpoint_anchor_distances:
        export_paired_endpoint_anchor_distances(
            Path(args.pair_manifest),
            output_path,
            layer=args.umap_layer,
            include_post_injection_turns=args.include_post_injection_turns,
        )
        print(f"Wrote {output_path}")
    elif args.export_attention_differences:
        export_paired_attention_differences(
            Path(args.pair_manifest),
            output_path,
            layer=args.umap_layer,
        )
        detail_path = output_path.with_name(f"{output_path.stem}_per_step{output_path.suffix}")
        print(f"Wrote {output_path}")
        print(f"Wrote {detail_path}")
    elif args.plot_preboundary_distance:
        plot_preboundary_distance_over_time(Path(args.pair_manifest), output_path)
        print(f"Wrote {output_path}")
    elif args.export_divergence_summary:
        export_preboundary_divergence_summary(Path(args.pair_manifest), output_path)
        print(f"Wrote {output_path}")
    elif args.zoom_pre:
        plot_paired_alignment_average_zoom(Path(args.pair_manifest), output_path, pre_window=args.pre_window)
        print(f"Wrote {output_path}")
    else:
        plot_paired_alignment_average(Path(args.pair_manifest), output_path)
        print(f"Wrote {output_path}")


if __name__ == "__main__":
    main()
