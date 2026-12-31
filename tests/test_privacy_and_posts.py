"""Privacy, Yelp licensing, and LinkedIn post guardrails."""

from __future__ import annotations

import csv
import json
import subprocess
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from yelp_lab.constants import FORBIDDEN_AGGREGATE_COLUMNS, RAW_YELP_FILES
from yelp_lab.text_features import PUBLIC_TERM_BLOCKLIST, TfidfOOFStacker

MAX_LINKEDIN_POST_CHARS = 3000


def test_gitignore_excludes_raw_and_local_yelp_data(repo_root: Path) -> None:
    gitignore = (repo_root / ".gitignore").read_text(encoding="utf-8")
    for required_rule in ("data/raw/", "data/local/", "*.parquet", "results/", "docs/posts/"):
        assert required_rule in gitignore, f"Missing .gitignore rule: {required_rule}"


def test_no_raw_yelp_or_parquet_files_tracked_in_git(repo_root: Path) -> None:
    result = subprocess.run(
        ["git", "ls-files"],
        cwd=repo_root,
        check=True,
        capture_output=True,
        text=True,
    )
    tracked_files = [line.strip() for line in result.stdout.splitlines() if line.strip()]
    for rel_path in tracked_files:
        assert not rel_path.startswith("data/raw/"), f"Raw Yelp data tracked: {rel_path}"
        assert not rel_path.startswith("data/local/"), f"Local parquet tracked: {rel_path}"
        assert not rel_path.startswith("results/"), f"Derived Yelp output tracked: {rel_path}"
        assert not rel_path.startswith("docs/posts/"), f"LinkedIn draft tracked: {rel_path}"
        assert not rel_path.endswith(".parquet"), f"Parquet file tracked: {rel_path}"
        if Path(rel_path).name in RAW_YELP_FILES.values():
            assert rel_path.startswith("tests/fixtures/raw_yelp/"), (
                f"Unexpected raw Yelp JSON outside synthetic fixtures: {rel_path}"
            )


def test_synthetic_fixtures_use_only_synthetic_ids(synthetic_raw_dir: Path) -> None:
    for filename in RAW_YELP_FILES.values():
        path = synthetic_raw_dir / filename
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line:
                continue
            row = json.loads(line)
            for id_col in ("business_id", "user_id", "review_id"):
                if id_col in row:
                    assert str(row[id_col]).startswith("syn_"), (
                        f"Non-synthetic ID in {filename}: {id_col}={row[id_col]}"
                    )


def test_aggregate_results_csvs_contain_no_row_level_identifiers(repo_root: Path) -> None:
    results_dir = repo_root / "results"
    if not results_dir.exists():
        return
    for csv_path in sorted(results_dir.rglob("*.csv")):
        with csv_path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.reader(handle)
            header = next(reader, [])
        lowered = {col.strip().lower() for col in header}
        violations = lowered & FORBIDDEN_AGGREGATE_COLUMNS
        assert not violations, f"Forbidden columns {violations} found in {csv_path}"


def test_linkedin_post_drafts_respect_length_and_style_rules(repo_root: Path) -> None:
    posts_dir = repo_root / "docs" / "posts"
    if not posts_dir.exists():
        return
    for post_path in sorted(posts_dir.glob("post_*.md")):
        content = post_path.read_text(encoding="utf-8")
        assert len(content) <= MAX_LINKEDIN_POST_CHARS, (
            f"{post_path.name} exceeds {MAX_LINKEDIN_POST_CHARS} chars ({len(content)})"
        )
        assert "\u2014" not in content, f"Em-dash found in {post_path.name}"


def test_top_text_signals_excludes_blocklisted_terms() -> None:
    assert len(PUBLIC_TERM_BLOCKLIST) == 0, "Keep real business/slang terms out of tracked code"

    stacker = TfidfOOFStacker()
    vec = TfidfVectorizer()
    x_mat = vec.fit_transform(
        ["terrible service alpha", "amazing food beta", "bad alpha", "great beta"]
    )
    clf = LogisticRegression().fit(x_mat, np.array([1, 0, 1, 0]))
    stacker.vectorizer_ = vec
    stacker.model_ = clf

    filtered = stacker.extract_top_terms(top_k=5, exclude_terms=["alpha", "beta"])
    terms = {t.lower() for t in filtered["term"].to_list()}
    assert "alpha" not in terms
    assert "beta" not in terms
    assert len(terms) > 0


def test_committed_notebooks_have_cleared_outputs_and_clean_metadata(repo_root: Path) -> None:
    notebooks_dir = repo_root / "notebooks"
    if not notebooks_dir.exists():
        return
    for nb_path in sorted(notebooks_dir.glob("*.ipynb")):
        notebook = json.loads(nb_path.read_text(encoding="utf-8"))
        for idx, cell in enumerate(notebook.get("cells", [])):
            assert "execution" not in cell.get("metadata", {}), (
                f"{nb_path.name} cell {idx} has stale metadata.execution timestamps"
            )
            if cell.get("cell_type") == "code":
                assert not cell.get("outputs"), (
                    f"{nb_path.name} cell {idx} has non-empty executed outputs"
                )
                assert cell.get("execution_count") is None, (
                    f"{nb_path.name} cell {idx} has non-null execution_count"
                )
