"""Shared pytest fixtures for yelp-tabular-text-lab."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

os.environ.setdefault("SKB_DATA_DIRECTORY", str(Path(tempfile.gettempdir()) / "skrub_data"))
os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "mplcache"))

import pytest  # noqa: E402

from tests.fixtures.synthetic_yelp import write_synthetic_yelp_dataset

REPO_ROOT = Path(__file__).resolve().parent.parent
STATIC_SYNTHETIC_RAW_DIR = Path(__file__).resolve().parent / "fixtures" / "raw_yelp"


@pytest.fixture(scope="session")
def repo_root() -> Path:
    """Path to the repository root."""
    return REPO_ROOT


@pytest.fixture(scope="session")
def synthetic_raw_dir() -> Path:
    """Path to the committed 5-table synthetic Yelp NDJSON fixtures."""
    return STATIC_SYNTHETIC_RAW_DIR


@pytest.fixture
def tmp_synthetic_raw_dir(tmp_path: Path) -> Path:
    """Fresh writable copy of the 5 synthetic Yelp NDJSON tables for mutation tests."""
    raw_dir = tmp_path / "raw_yelp"
    write_synthetic_yelp_dataset(raw_dir)
    return raw_dir
