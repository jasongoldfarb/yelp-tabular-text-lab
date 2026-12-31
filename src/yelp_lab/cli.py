"""Command-line interface for yelp-tabular-text-lab."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

from yelp_lab import __version__
from yelp_lab.constants import (
    DEFAULT_HOLDOUT_METRO,
    DEFAULT_MAX_PRIOR_REVIEWS,
    DEFAULT_MAX_PRIOR_TIPS,
    DEFAULT_PRIMARY_METRO,
)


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

    eda_cmd = subparsers.add_parser(
        "eda",
        help="Export Part 1 aggregate-only EDA & raw-table profile CSVs.",
    )
    eda_cmd.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    eda_cmd.add_argument("--data-dir", type=Path, default=Path("data/local"))
    eda_cmd.add_argument("--out-dir", type=Path, default=Path("results/part1"))
    eda_cmd.add_argument(
        "--metro",
        default=None,
        help=(
            "Primary metro (defaults to manifest.json in --data-dir, "
            f"falling back to {DEFAULT_PRIMARY_METRO})."
        ),
    )
    eda_cmd.add_argument(
        "--holdout-metro",
        default=None,
        help=(
            "Holdout metro (defaults to manifest.json in --data-dir, "
            f"falling back to {DEFAULT_HOLDOUT_METRO})."
        ),
    )

    bench_cmd = subparsers.add_parser(
        "benchmark",
        help="Train M0-M3+ models on primary train split and score Val/Test A/B/C.",
    )
    bench_cmd.add_argument("--data-dir", type=Path, default=Path("data/local"))
    bench_cmd.add_argument("--out-dir", type=Path, default=Path("data/local/predictions"))
    bench_cmd.add_argument("--results-dir", type=Path, default=Path("results/part2"))
    bench_cmd.add_argument(
        "--metro",
        default=None,
        help=(
            "Primary metro (defaults to manifest.json in --data-dir, "
            f"falling back to {DEFAULT_PRIMARY_METRO})."
        ),
    )
    bench_cmd.add_argument(
        "--holdout-metro",
        default=None,
        help=(
            "Holdout metro (defaults to manifest.json in --data-dir, "
            f"falling back to {DEFAULT_HOLDOUT_METRO})."
        ),
    )
    bench_cmd.add_argument("--with-embeddings", action="store_true")

    eval_cmd = subparsers.add_parser(
        "evaluate",
        help="Run aggregate metrics, paired bootstraps, calibration, and error slices.",
    )
    eval_cmd.add_argument("--part", type=int, choices=[2, 3], default=2)
    eval_cmd.add_argument("--pred-dir", type=Path, default=Path("data/local/predictions"))
    eval_cmd.add_argument("--out-dir", type=Path, default=None)
    eval_cmd.add_argument(
        "--eval-only",
        action="store_true",
        help=(
            "Explicitly confirm evaluation-only execution from saved prediction parquets "
            "(no model retraining)."
        ),
    )
    eval_cmd.add_argument("--n-bootstraps", type=int, default=5000)

    carousels_cmd = subparsers.add_parser(
        "carousels",
        help="Generate 2-slide PDF carousels from frozen aggregate CSVs.",
    )
    carousels_cmd.add_argument("--part", type=int, choices=[1, 2, 3], default=1)
    carousels_cmd.add_argument("--results-dir", type=Path, default=Path("results"))
    carousels_cmd.add_argument("--out-dir", type=Path, default=Path("results/carousels"))
    carousels_cmd.add_argument("--preview-dir", type=Path, default=None)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "build":
        from yelp_lab.build import build_metro_datasets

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

    if args.command == "eda":
        from yelp_lab.eda import run_part1_eda

        written = run_part1_eda(
            raw_dir=args.raw_dir,
            data_dir=args.data_dir,
            out_dir=args.out_dir,
            primary_metro=args.metro,
            holdout_metro=args.holdout_metro,
        )
        print(f"Wrote {len(written)} aggregate CSVs to {args.out_dir}:")
        for name in sorted(written):
            print(f"  - {name}")
        return 0

    if args.command == "benchmark":
        from yelp_lab.benchmark import run_benchmark

        manifest = run_benchmark(
            data_dir=args.data_dir,
            out_dir=args.out_dir,
            results_dir=args.results_dir,
            primary_metro=args.metro,
            holdout_metro=args.holdout_metro,
            with_embeddings=args.with_embeddings,
        )
        print(f"Benchmark complete! Models trained: {manifest['models']}")
        for m_key, t_info in manifest["timings_seconds"].items():
            print(
                f"  - {m_key:<8} feature={t_info['feature_seconds']:>6.2f}s  "
                f"train={t_info['train_seconds']:>6.2f}s"
            )
        print(f"Manifest written to {args.out_dir / 'runtime_and_manifest.json'}")
        return 0

    if args.command == "evaluate":
        from yelp_lab.evaluation import evaluate_part2, evaluate_part3

        out_dir = args.out_dir if args.out_dir is not None else Path(f"results/part{args.part}")
        if args.part == 2:
            written = evaluate_part2(
                pred_dir=args.pred_dir,
                out_dir=out_dir,
                n_bootstraps=args.n_bootstraps,
            )
        else:
            written = evaluate_part3(
                pred_dir=args.pred_dir,
                out_dir=out_dir,
                n_bootstraps=args.n_bootstraps,
            )
        print(f"Wrote {len(written)} aggregate CSVs to {out_dir}:")
        for name in sorted(written):
            print(f"  - {name}")
        return 0

    if args.command == "carousels":
        from yelp_lab.carousels import (
            build_part1_carousel,
            build_part2_carousel,
            build_part3_carousel,
        )

        if args.part == 1:
            pdf_path = build_part1_carousel(
                results_dir=args.results_dir,
                out_pdf=args.out_dir / "part1_eda_carousel.pdf",
                preview_dir=args.preview_dir,
            )
            print(f"Carousel written to {pdf_path}")
            return 0
        if args.part == 2:
            pdf_path = build_part2_carousel(
                results_dir=args.results_dir,
                out_pdf=args.out_dir / "part2_text_ladder_carousel.pdf",
                preview_dir=args.preview_dir,
            )
            print(f"Carousel written to {pdf_path}")
            return 0
        if args.part == 3:
            pdf_path = build_part3_carousel(
                results_dir=args.results_dir,
                out_pdf=args.out_dir / "part3_generalization_carousel.pdf",
                preview_dir=args.preview_dir,
            )
            print(f"Carousel written to {pdf_path}")
            return 0
        raise ValueError(f"Unsupported carousel part: {args.part!r}")

    raise ValueError(f"Unsupported command: {args.command!r}")


if __name__ == "__main__":
    raise SystemExit(main())
