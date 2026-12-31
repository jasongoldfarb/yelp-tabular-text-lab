"""Shared test helpers for synthetic embeddings and in-memory notebook execution."""

from __future__ import annotations

import json
import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np


def mock_encoder(texts: Sequence[str], dim: int = 8) -> np.ndarray:
    """Deterministic unit-norm embedding encoder for CI (no HuggingFace download)."""
    out = np.zeros((len(texts), dim), dtype=np.float32)
    for i, text in enumerate(texts):
        words = text.lower().split()
        if not words:
            continue
        for w in words:
            h = sum(ord(ch) for ch in w)
            out[i, h % dim] += 1.0
        norm = float(np.linalg.norm(out[i]))
        if norm > 0:
            out[i] /= norm
    return out.astype(np.float16)


def execute_notebook_in_memory(notebook_path: Path, results_root: Path) -> dict[str, Any]:
    """Execute all code cells of ``notebook_path`` in-memory against ``results_root``.

    Runs without requiring ``nbclient`` or ``jupyter`` so it works under minimal CI installs.
    """
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    nb = json.loads(notebook_path.read_text(encoding="utf-8"))
    work_dir = results_root.parent / "_nb_cwd"
    work_dir.mkdir(parents=True, exist_ok=True)
    # Notebook cells load Path("../results/partX") relative to work_dir.
    if work_dir.parent / "results" != results_root:
        raise ValueError(f"Expected results_root to be named 'results', got {results_root}")

    prev_cwd = Path.cwd()
    orig_show = plt.show
    ns: dict[str, Any] = {"__name__": "__main__"}
    try:
        os.chdir(work_dir)
        plt.show = lambda *_args, **_kwargs: plt.close("all")
        for idx, cell in enumerate(nb.get("cells", [])):
            if cell.get("cell_type") != "code":
                continue
            code = "".join(cell.get("source", []))
            exec(compile(code, f"{notebook_path.name}#cell-{idx}", "exec"), ns)
    finally:
        plt.show = orig_show
        plt.close("all")
        os.chdir(prev_cwd)
    return ns
