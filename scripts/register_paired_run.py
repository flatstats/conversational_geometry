from __future__ import annotations

import argparse
import json
from pathlib import Path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Register a paired interactive control/injection run and print canonical output directories."
    )
    parser.add_argument("--pair-label", required=True, help="Stable label for this pair, e.g. session_01")
    parser.add_argument(
        "--manifest",
        default="examples/paired_run_manifest.json",
        help="JSON manifest used by scripts/analyze_paired_runs.py",
    )
    parser.add_argument(
        "--runs-root",
        default="runs/interactive_pairs",
        help="Root directory under which pair folders will be organized",
    )
    parser.add_argument(
        "--replace",
        action="store_true",
        help="Replace an existing manifest entry with the same label instead of failing",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    manifest_path = Path(args.manifest)
    runs_root = Path(args.runs_root)

    pair_root = runs_root / args.pair_label
    baseline_dir = pair_root / "control"
    injected_dir = pair_root / "injection"

    if manifest_path.exists():
        payload = json.loads(manifest_path.read_text())
        if not isinstance(payload, list):
            raise SystemExit(f"{manifest_path} must contain a JSON list.")
    else:
        payload = []
        manifest_path.parent.mkdir(parents=True, exist_ok=True)

    entry = {
        "label": args.pair_label,
        "injected_run_dir": str(injected_dir),
        "baseline_run_dir": str(baseline_dir),
    }

    existing_index = next((idx for idx, item in enumerate(payload) if item.get("label") == args.pair_label), None)
    if existing_index is not None:
        if not args.replace:
            raise SystemExit(
                f"Pair label {args.pair_label!r} already exists in {manifest_path}. Use --replace to overwrite it."
            )
        payload[existing_index] = entry
    else:
        payload.append(entry)

    manifest_path.write_text(json.dumps(payload, indent=2) + "\n")

    print(f"Registered pair {args.pair_label}")
    print(f"Manifest: {manifest_path}")
    print(f"Control output dir: {baseline_dir}")
    print(f"Injection output dir: {injected_dir}")
    print()
    print("Suggested pattern:")
    print(f"1. Run the no-injection chat into {baseline_dir}")
    print(f"2. Run the injected chat into {injected_dir}")
    print(f"3. Re-run scripts/analyze_paired_runs.py with {manifest_path}")


if __name__ == "__main__":
    main()
