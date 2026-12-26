"""Command-line interface for yelp-tabular-text-lab."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

from yelp_lab import __version__
from yelp_lab.build import build_metro_datasets
from yelp_lab.constants import DEFAULT_HOLDOUT_METRO, DEFAULT_PRIMARY_METRO
from yelp_lab.point_in_time import DEFAULT_MAX_PRIOR_REVIEWS, DEFAULT_MAX_PRIOR_TIPS


def build_parser() -> argparse.ArgumentParser:
    """Construct the top-level CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="yelp-lab",
        description="Point-in-time tabular + text ML lab on the Yelp Open Dataset.",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )

    subparsers = parser.add_subparsers(dest="command", required=True)

    build_cmd = subparsers.add_parser(
        "build",
        help="Extract primary and holdout metro slices from raw Yelp JSON tables.",
    )
    build_cmd.add_argument(
        "--raw-dir",
        type=Path,
        default=Path("data/raw"),
        help="Directory containing the 5 raw yelp_academic_dataset_*.json files.",
    )
    build_cmd.add_argument(
        "--out-dir",
        type=Path,
        default=Path("data/local"),
        help="Output directory for local row-level parquet tables and manifest.",
    )
    build_cmd.add_argument(
        "--metro",
        default=DEFAULT_PRIMARY_METRO,
        help=f"Primary metro city to extract (default: {DEFAULT_PRIMARY_METRO}).",
    )
    build_cmd.add_argument(
        "--holdout-metro",
        default=DEFAULT_HOLDOUT_METRO,
        help=f"Out-of-geography transfer metro (default: {DEFAULT_HOLDOUT_METRO}).",
    )
    build_cmd.add_argument(
        "--max-prior-reviews",
        type=int,
        default=DEFAULT_MAX_PRIOR_REVIEWS,
        help=f"Max prior business reviews kept per anchor (default: {DEFAULT_MAX_PRIOR_REVIEWS}).",
    )
    build_cmd.add_argument(
        "--max-prior-tips",
        type=int,
        default=DEFAULT_MAX_PRIOR_TIPS,
        help=f"Max prior business tips kept per anchor (default: {DEFAULT_MAX_PRIOR_TIPS}).",
    )

    bench_cmd = subparsers.add_parser(
        "benchmark",
        help="Train M0-M3 models on primary train split and score Test A/B/C.",
    )
    bench_cmd.add_argument("--data-dir", type=Path, default=Path("data/local"))
    bench_cmd.add_argument("--out-dir", type=Path, default=Path("data/local/predictions"))
    bench_cmd.add_argument("--with-embeddings", action="store_true")

    eval_cmd = subparsers.add_parser(
        "evaluate",
        help="Run aggregate metrics, paired bootstraps, calibration, and error slices.",
    )
    eval_cmd.add_argument("--pred-dir", type=Path, default=Path("data/local/predictions"))
    eval_cmd.add_argument("--out-dir", type=Path, default=Path("results"))
    eval_cmd.add_argument("--eval-only", action="store_true")

    carousels_cmd = subparsers.add_parser(
        "carousels",
        help="Generate 2-slide PDF carousels from frozen aggregate CSVs.",
    )
    carousels_cmd.add_argument("--results-dir", type=Path, default=Path("results"))
    carousels_cmd.add_argument("--out-dir", type=Path, default=Path("results/carousels"))

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "build":
        manifest = build_metro_datasets(
            raw_dir=args.raw_dir,
            out_dir=args.out_dir,
            primary_metro=args.metro,
            holdout_metro=args.holdout_metro,
            max_prior_reviews=args.max_prior_reviews,
            max_prior_tips=args.max_prior_tips,
        )
        for role in ("primary", "holdout"):
            info = manifest["metros"][role]
            counts = info["counts"]
            print(
                f"[{role}] {info['city']}: "
                f"{counts['businesses']} businesses, "
                f"{counts['reviews']} reviews, "
                f"{counts['users']} users, "
                f"{counts['tips']} tips, "
                f"{counts['checkin_events']} checkins | "
                f"splits={info['split_counts']}"
            )
        print(f"Manifest written to {args.out_dir / 'manifest.json'}")
        return 0

    raise NotImplementedError(
        f"Subcommand '{args.command}' is scaffolded and will be implemented in Parts 2-3."
    )


if __name__ == "__main__":
    raise SystemExit(main())
