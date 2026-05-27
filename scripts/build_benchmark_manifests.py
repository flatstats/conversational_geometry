from __future__ import annotations

import argparse
import json
from pathlib import Path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build one-case pair manifests for benchmark conversation sets."
    )
    parser.add_argument(
        "--benchmark-index",
        required=True,
        help="Path to a benchmark_index.json file with question_mark_conversation and ellipsis_conversation entries.",
    )
    parser.add_argument(
        "--runs-root",
        required=True,
        help="Root directory where paired question_mark/ellipsis run outputs will live.",
    )
    parser.add_argument(
        "--manifest-dir",
        help="Directory to write per-case manifest files into. Defaults to the benchmark index directory.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite existing manifest files instead of failing.",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    benchmark_index_path = Path(args.benchmark_index)
    runs_root = Path(args.runs_root)
    manifest_dir = Path(args.manifest_dir) if args.manifest_dir else benchmark_index_path.parent

    payload = json.loads(benchmark_index_path.read_text())
    if not isinstance(payload, list) or not payload:
        raise SystemExit(f"{benchmark_index_path} must contain a non-empty JSON list.")

    manifest_dir.mkdir(parents=True, exist_ok=True)

    written_paths: list[Path] = []
    for entry in payload:
        if not isinstance(entry, dict):
            raise SystemExit("Each benchmark entry must be a JSON object.")
        slug = entry.get("slug")
        if not isinstance(slug, str) or not slug:
            raise SystemExit("Each benchmark entry must contain a non-empty string slug.")

        manifest_path = manifest_dir / f"{slug}_manifest.json"
        if manifest_path.exists() and not args.force:
            raise SystemExit(f"{manifest_path} already exists. Use --force to overwrite it.")

        pair_manifest = [
            {
                "label": slug,
                "injected_run_dir": str(runs_root / slug / "ellipsis"),
                "baseline_run_dir": str(runs_root / slug / "question_mark"),
            }
        ]
        manifest_path.write_text(json.dumps(pair_manifest, indent=2) + "\n")
        written_paths.append(manifest_path)

    print(f"Wrote {len(written_paths)} manifest file(s) to {manifest_dir}")
    for manifest_path in written_paths:
        print(manifest_path)


if __name__ == "__main__":
    main()
