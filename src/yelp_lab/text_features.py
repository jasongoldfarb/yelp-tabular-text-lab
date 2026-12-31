"""4-tier point-in-time text feature builders (fit strictly on primary Train).

Tiers:
  1. M1+  — Zero-NLP Text Metadata & Missingness Stats (precomputed in prior_texts.parquet)
  2. M2a  — TF-IDF (1-2 grams) encode-once + sparse pooling + Business-Grouped OOF LogReg
  3. M2b  — TF-IDF + 30-dim TruncatedSVD via skrub.StringEncoder (encode-once + sparse pooling)
  4. M3   — all-MiniLM-L6-v2 Dense Sentence Embeddings (encode-once local cache + mean-pool
            + Business-Grouped Out-of-Fold L2 LogisticRegression Stack)
"""

from __future__ import annotations

import os
import tempfile
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
import polars as pl
from scipy.sparse import csr_matrix
from scipy.special import logit
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import normalize

if TYPE_CHECKING:
    from skrub import StringEncoder

DEFAULT_MINILM_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
_PROB_EPS = 1e-6

# Optional default terms excluded from exported term tables.
# Keep empty in tracked source; supply city-specific or sensitive terms locally via
# ``extract_top_terms(exclude_terms=...)`` so no real business names or slang live in git.
PUBLIC_TERM_BLOCKLIST: frozenset[str] = frozenset()


def _safe_logit(probs: np.ndarray) -> np.ndarray:
    clipped = np.clip(probs.astype(np.float64), _PROB_EPS, 1.0 - _PROB_EPS)
    return logit(clipped).astype(np.float32)


def _make_group_splits(
    groups: np.ndarray,
    n_splits: int,
) -> list[tuple[np.ndarray, np.ndarray]]:
    unique_groups = np.unique(groups)
    effective_splits = min(n_splits, len(unique_groups))
    if effective_splits < 2:
        raise ValueError(
            f"Need at least 2 unique business groups for OOF CV, got {len(unique_groups)}"
        )
    gkf = GroupKFold(n_splits=effective_splits)
    dummy_x = np.zeros(len(groups), dtype=np.int8)
    return list(gkf.split(dummy_x, groups=groups))


def _collect_unique_doc_table(
    *,
    prior_windows: pl.DataFrame,
    reviews: pl.DataFrame,
    tips: pl.DataFrame | None,
    include_tips: bool = True,
) -> tuple[list[str], list[str], dict[str, int]]:
    """Collect unique ``(doc_key, text)`` pairs strictly referenced by ``prior_windows``.

    Keys are prefixed with ``"r:"`` for reviews and ``"t:"`` for tips and sorted
    deterministically so encoding order and fitted transforms are reproducible.
    """
    ref_rev_ids = (
        prior_windows.select(pl.col("prior_review_ids").explode())
        .drop_nulls()
        .unique()
        .to_series()
        .to_list()
    )
    doc_keys: list[str] = []
    texts: list[str] = []

    if ref_rev_ids:
        rev_sub = (
            reviews.select(["review_id", "text"])
            .join(pl.DataFrame({"review_id": ref_rev_ids}), on="review_id", how="semi")
            .unique(subset=["review_id"], keep="first")
            .sort("review_id")
        )
        for rid, txt in rev_sub.iter_rows():
            cleaned = (txt or "").strip()
            if cleaned:
                doc_keys.append(f"r:{rid}")
                texts.append(cleaned)

    if include_tips and tips is not None and not tips.is_empty():
        ref_tip_ids = (
            prior_windows.select(pl.col("prior_tip_ids").explode())
            .drop_nulls()
            .unique()
            .to_series()
            .to_list()
        )
        if ref_tip_ids:
            tip_sub = (
                tips.select(["tip_id", "text"])
                .join(pl.DataFrame({"tip_id": ref_tip_ids}), on="tip_id", how="semi")
                .unique(subset=["tip_id"], keep="first")
                .sort("tip_id")
            )
            for tid, txt in tip_sub.iter_rows():
                cleaned = (txt or "").strip()
                if cleaned:
                    doc_keys.append(f"t:{tid}")
                    texts.append(cleaned)

    doc_key_to_idx = {key: idx for idx, key in enumerate(doc_keys)}
    return doc_keys, texts, doc_key_to_idx


def _build_pooling_matrix(
    *,
    prior_windows: pl.DataFrame,
    doc_key_to_idx: dict[str, int],
    include_tips: bool = True,
) -> csr_matrix:
    """Build row-normalized CSR incidence matrix ``M`` of shape ``(n_anchors, n_unique_docs)``."""
    n_rows = prior_windows.height
    n_docs = len(doc_key_to_idx)
    if n_rows == 0 or n_docs == 0:
        return csr_matrix((n_rows, n_docs), dtype=np.float32)

    rev_lists = prior_windows["prior_review_ids"].to_list()
    tip_lists = (
        prior_windows["prior_tip_ids"].to_list()
        if include_tips and "prior_tip_ids" in prior_windows.columns
        else [[] for _ in range(n_rows)]
    )

    indptr = np.zeros(n_rows + 1, dtype=np.int64)
    indices_parts: list[int] = []
    data_parts: list[float] = []

    for row_idx, (rids, tids) in enumerate(zip(rev_lists, tip_lists, strict=True)):
        row_cols: list[int] = []
        if rids:
            for rid in rids:
                idx = doc_key_to_idx.get(f"r:{rid}")
                if idx is not None:
                    row_cols.append(idx)
        if include_tips and tids:
            for tid in tids:
                idx = doc_key_to_idx.get(f"t:{tid}")
                if idx is not None:
                    row_cols.append(idx)
        cnt = len(row_cols)
        if cnt > 0:
            w = 1.0 / cnt
            indices_parts.extend(row_cols)
            data_parts.extend([w] * cnt)
        indptr[row_idx + 1] = len(indices_parts)

    return csr_matrix(
        (
            np.asarray(data_parts, dtype=np.float32),
            np.asarray(indices_parts, dtype=np.int32),
            indptr,
        ),
        shape=(n_rows, n_docs),
        dtype=np.float32,
    )


@dataclass
class TfidfOOFStacker:
    """Tier 2a: Encode-once TF-IDF (1-2 grams) + sparse pooling + GroupKFold OOF LogReg."""

    max_features: int = 50_000
    min_df: int = 20
    c_reg: float = 1.0
    n_splits: int = 5
    random_state: int = 42

    vectorizer_: TfidfVectorizer | None = None
    model_: LogisticRegression | None = None
    base_rate_: float = 0.2
    _empty_corpus_: bool = False

    def fit_transform_oof(
        self,
        *,
        prior_windows: pl.DataFrame,
        reviews: pl.DataFrame,
        tips: pl.DataFrame | None,
        y: np.ndarray,
        business_ids: np.ndarray,
    ) -> dict[str, np.ndarray]:
        """Fit TF-IDF on unique Train prior docs, pool via CSR, and return OOF predictions."""
        t0 = time.perf_counter()
        n_rows = prior_windows.height
        self.base_rate_ = float(np.mean(y)) if len(y) > 0 else 0.2
        self._empty_corpus_ = False

        _, unique_texts, doc_map = _collect_unique_doc_table(
            prior_windows=prior_windows,
            reviews=reviews,
            tips=tips,
            include_tips=True,
        )
        if not unique_texts:
            self.vectorizer_ = None
            self.model_ = None
            self._empty_corpus_ = True
            nan_arr = np.full(n_rows, np.nan, dtype=np.float32)
            print(
                "  [M2a] No prior texts in Train split; returning all-NaN OOF features.", flush=True
            )
            return {"tfidf_oof_prob": nan_arr.copy(), "tfidf_oof_logit": nan_arr.copy()}

        eff_min_df = self.min_df if len(unique_texts) >= 500 else 1
        print(f"  [M2a] Fitting TF-IDF on {len(unique_texts):,} unique Train docs...", flush=True)

        self.vectorizer_ = TfidfVectorizer(
            ngram_range=(1, 2),
            max_features=self.max_features,
            min_df=eff_min_df,
            sublinear_tf=True,
            stop_words="english",
            dtype=np.float32,
        )
        try:
            x_unique = self.vectorizer_.fit_transform(unique_texts)
        except ValueError as exc:
            if "empty vocabulary" not in str(exc).lower():
                raise
            self.vectorizer_ = None
            self.model_ = None
            self._empty_corpus_ = True
            nan_arr = np.full(n_rows, np.nan, dtype=np.float32)
            print(
                "  [M2a] Empty TF-IDF vocabulary in Train split; returning all-NaN OOF features.",
                flush=True,
            )
            return {"tfidf_oof_prob": nan_arr.copy(), "tfidf_oof_logit": nan_arr.copy()}
        m_pool = _build_pooling_matrix(
            prior_windows=prior_windows,
            doc_key_to_idx=doc_map,
            include_tips=True,
        )
        x_tfidf = normalize(m_pool @ x_unique, norm="l2", axis=1, copy=False)
        print(
            f"  [M2a] Pooled Train matrix {x_tfidf.shape} (nnz={x_tfidf.nnz:,}) "
            f"in {time.perf_counter() - t0:.1f}s",
            flush=True,
        )

        oof_prob = np.full(n_rows, np.nan, dtype=np.float32)
        has_text = prior_windows["has_prior_text"].to_numpy().astype(bool)

        splits = _make_group_splits(business_ids, self.n_splits)
        for fold_idx, (tr_idx, va_idx) in enumerate(splits, start=1):
            tr_mask = tr_idx[has_text[tr_idx]]
            if len(tr_mask) == 0 or len(np.unique(y[tr_mask])) < 2:
                oof_prob[va_idx] = self.base_rate_
                continue
            clf = LogisticRegression(
                C=self.c_reg,
                max_iter=500,
                solver="lbfgs",
                random_state=self.random_state,
            )
            clf.fit(x_tfidf[tr_mask], y[tr_mask])
            oof_prob[va_idx] = clf.predict_proba(x_tfidf[va_idx])[:, 1].astype(np.float32)
            print(f"  [M2a] Completed OOF fold {fold_idx}/{len(splits)}", flush=True)

        oof_prob[~has_text] = np.nan
        oof_logit = np.where(
            has_text, _safe_logit(np.nan_to_num(oof_prob, nan=self.base_rate_)), np.nan
        ).astype(np.float32)

        fit_mask = np.flatnonzero(has_text)
        self.model_ = LogisticRegression(
            C=self.c_reg,
            max_iter=500,
            solver="lbfgs",
            random_state=self.random_state,
        )
        if len(fit_mask) > 0 and len(np.unique(y[fit_mask])) >= 2:
            self.model_.fit(x_tfidf[fit_mask], y[fit_mask])
        else:
            self.model_.fit(x_tfidf, y)
        print(f"  [M2a] Train fit complete in {time.perf_counter() - t0:.1f}s", flush=True)

        return {"tfidf_oof_prob": oof_prob, "tfidf_oof_logit": oof_logit}

    def transform(
        self,
        *,
        prior_windows: pl.DataFrame,
        reviews: pl.DataFrame,
        tips: pl.DataFrame | None,
    ) -> dict[str, np.ndarray]:
        """Score Val/Test/Holdout windows via encode-once TF-IDF + sparse CSR pooling."""
        n_rows = prior_windows.height
        if self._empty_corpus_:
            nan_arr = np.full(n_rows, np.nan, dtype=np.float32)
            return {"tfidf_oof_prob": nan_arr.copy(), "tfidf_oof_logit": nan_arr.copy()}
        if self.vectorizer_ is None or self.model_ is None:
            raise RuntimeError("TfidfOOFStacker must be fit before transform().")
        _, unique_texts, doc_map = _collect_unique_doc_table(
            prior_windows=prior_windows,
            reviews=reviews,
            tips=tips,
            include_tips=True,
        )
        has_text = prior_windows["has_prior_text"].to_numpy().astype(bool)
        if not unique_texts:
            nan_arr = np.full(n_rows, np.nan, dtype=np.float32)
            return {"tfidf_oof_prob": nan_arr.copy(), "tfidf_oof_logit": nan_arr.copy()}

        x_unique = self.vectorizer_.transform(unique_texts)
        m_pool = _build_pooling_matrix(
            prior_windows=prior_windows,
            doc_key_to_idx=doc_map,
            include_tips=True,
        )
        x_tfidf = normalize(m_pool @ x_unique, norm="l2", axis=1, copy=False)

        probs = self.model_.predict_proba(x_tfidf)[:, 1].astype(np.float32)
        probs[~has_text] = np.nan
        logits = np.where(
            has_text, _safe_logit(np.nan_to_num(probs, nan=self.base_rate_)), np.nan
        ).astype(np.float32)
        return {"tfidf_oof_prob": probs, "tfidf_oof_logit": logits}

    def extract_top_terms(
        self,
        top_k: int = 20,
        exclude_terms: Sequence[str] | None = None,
    ) -> pl.DataFrame:
        """Return top negative-driving and positive-driving TF-IDF n-grams (aggregate only)."""
        if self._empty_corpus_:
            return pl.DataFrame(
                schema={
                    "direction": pl.String,
                    "rank": pl.Int64,
                    "term": pl.String,
                    "coef": pl.Float64,
                }
            )
        if self.vectorizer_ is None or self.model_ is None:
            raise RuntimeError("TfidfOOFStacker must be fit before extract_top_terms().")
        blocked = set(PUBLIC_TERM_BLOCKLIST)
        if exclude_terms:
            blocked.update(t.strip().lower() for t in exclude_terms)
        vocab = self.vectorizer_.get_feature_names_out()
        coefs = self.model_.coef_.ravel()
        k = min(top_k, len(vocab) // 2 if len(vocab) >= 2 else len(vocab))

        pos_sorted = [
            int(i) for i in np.argsort(coefs)[::-1] if str(vocab[i]).lower() not in blocked
        ]
        neg_sorted = [int(i) for i in np.argsort(coefs) if str(vocab[i]).lower() not in blocked]
        pos_idx = pos_sorted[:k]
        neg_idx = neg_sorted[:k]

        rows: list[dict[str, Any]] = []
        for rank, idx in enumerate(pos_idx, start=1):
            rows.append(
                {
                    "direction": "negative_review_driver",
                    "rank": rank,
                    "term": str(vocab[idx]),
                    "coef": round(float(coefs[idx]), 4),
                }
            )
        for rank, idx in enumerate(neg_idx, start=1):
            rows.append(
                {
                    "direction": "positive_review_driver",
                    "rank": rank,
                    "term": str(vocab[idx]),
                    "coef": round(float(coefs[idx]), 4),
                }
            )
        return pl.DataFrame(rows)


@dataclass
class SkrubSVDEncoder:
    """Tier 2b: Encode-once TF-IDF (word 1-2g) + 30d TruncatedSVD via skrub.StringEncoder."""

    n_components: int = 30
    batch_size: int = 50_000
    random_state: int = 42

    encoder_: StringEncoder | None = None
    col_names_: tuple[str, ...] = ()
    _empty_corpus_: bool = False

    def fit_transform(
        self,
        *,
        prior_windows: pl.DataFrame,
        reviews: pl.DataFrame,
        tips: pl.DataFrame | None,
    ) -> dict[str, np.ndarray]:
        t0 = time.perf_counter()
        n_rows = prior_windows.height
        self._empty_corpus_ = False
        _, unique_texts, doc_map = _collect_unique_doc_table(
            prior_windows=prior_windows,
            reviews=reviews,
            tips=tips,
            include_tips=True,
        )
        if not unique_texts:
            self.encoder_ = None
            self._empty_corpus_ = True
            self.col_names_ = tuple(f"tfidf_svd_{i:02d}" for i in range(self.n_components))
            zeros = np.zeros((n_rows, len(self.col_names_)), dtype=np.float32)
            print("  [M2b] No prior texts in Train split; returning zero SVD features.", flush=True)
            return {name: zeros[:, i] for i, name in enumerate(self.col_names_)}

        os.environ.setdefault("SKB_DATA_DIRECTORY", str(Path(tempfile.gettempdir()) / "skrub_data"))
        from skrub import StringEncoder

        eff_components = min(self.n_components, max(2, len(unique_texts) - 1))
        print(
            f"  [M2b] Fitting skrub.StringEncoder ({eff_components}d) on "
            f"{len(unique_texts):,} unique Train docs...",
            flush=True,
        )
        self.encoder_ = StringEncoder(
            n_components=eff_components,
            vectorizer="tfidf",
            analyzer="word",
            ngram_range=(1, 2),
            stop_words="english",
            random_state=self.random_state,
        )
        series = pd.Series(unique_texts, name="prior_text", dtype="object")
        try:
            svd_unique = np.asarray(self.encoder_.fit_transform(series), dtype=np.float32)
        except ValueError as exc:
            if "empty vocabulary" not in str(exc).lower():
                raise
            self.encoder_ = None
            self._empty_corpus_ = True
            self.col_names_ = tuple(f"tfidf_svd_{i:02d}" for i in range(self.n_components))
            zeros = np.zeros((n_rows, len(self.col_names_)), dtype=np.float32)
            print(
                "  [M2b] Empty TF-IDF vocabulary in Train split; returning zero SVD features.",
                flush=True,
            )
            return {name: zeros[:, i] for i, name in enumerate(self.col_names_)}
        m_pool = _build_pooling_matrix(
            prior_windows=prior_windows,
            doc_key_to_idx=doc_map,
            include_tips=True,
        )
        mat = np.asarray(m_pool @ svd_unique, dtype=np.float32)
        actual_k = mat.shape[1]
        self.col_names_ = tuple(f"tfidf_svd_{i:02d}" for i in range(actual_k))
        print(
            f"  [M2b] Train SVD pooled {mat.shape} in {time.perf_counter() - t0:.1f}s", flush=True
        )
        return {name: mat[:, i] for i, name in enumerate(self.col_names_)}

    def transform(
        self,
        *,
        prior_windows: pl.DataFrame,
        reviews: pl.DataFrame,
        tips: pl.DataFrame | None,
    ) -> dict[str, np.ndarray]:
        n_rows = prior_windows.height
        if self._empty_corpus_:
            zeros = np.zeros((n_rows, len(self.col_names_)), dtype=np.float32)
            return {name: zeros[:, i] for i, name in enumerate(self.col_names_)}
        if self.encoder_ is None:
            raise RuntimeError("SkrubSVDEncoder must be fit before transform().")
        _, unique_texts, doc_map = _collect_unique_doc_table(
            prior_windows=prior_windows,
            reviews=reviews,
            tips=tips,
            include_tips=True,
        )
        if not unique_texts:
            zeros = np.zeros((n_rows, len(self.col_names_)), dtype=np.float32)
            return {name: zeros[:, i] for i, name in enumerate(self.col_names_)}

        chunks: list[np.ndarray] = []
        n_docs = len(unique_texts)
        for start in range(0, n_docs, self.batch_size):
            batch = pd.Series(
                unique_texts[start : start + self.batch_size], name="prior_text", dtype="object"
            )
            chunks.append(np.asarray(self.encoder_.transform(batch), dtype=np.float32))
        svd_unique = np.vstack(chunks)
        m_pool = _build_pooling_matrix(
            prior_windows=prior_windows,
            doc_key_to_idx=doc_map,
            include_tips=True,
        )
        mat = np.asarray(m_pool @ svd_unique, dtype=np.float32)
        return {name: mat[:, i] for i, name in enumerate(self.col_names_)}


def _default_minilm_encoder(
    texts: Sequence[str],
    model_name: str = DEFAULT_MINILM_MODEL,
    batch_size: int = 256,
    chunk_size: int = 50_000,
) -> np.ndarray:
    """Encode texts locally with sentence-transformers on MPS (Apple Silicon), CUDA, or CPU."""
    total = len(texts)
    if total == 0:
        return np.zeros((0, 384), dtype=np.float16)

    import torch
    from sentence_transformers import SentenceTransformer

    if torch.backends.mps.is_available():
        device = "mps"
    elif torch.cuda.is_available():
        device = "cuda"
    else:
        device = "cpu"

    print(
        f"  [MiniLM] Loading {model_name} on device={device} ({total:,} unique reviews)",
        flush=True,
    )
    model = SentenceTransformer(model_name, device=device)

    parts: list[np.ndarray] = []
    t0 = time.perf_counter()
    for start in range(0, total, chunk_size):
        end = min(start + chunk_size, total)
        emb_chunk = model.encode(
            list(texts[start:end]),
            batch_size=batch_size,
            show_progress_bar=False,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        parts.append(np.asarray(emb_chunk, dtype=np.float16))
        elapsed = time.perf_counter() - t0
        rate = end / max(elapsed, 1e-6)
        print(
            f"  [MiniLM] Encoded {end:,}/{total:,} ({rate:,.0f} rev/s, {elapsed:.1f}s elapsed)",
            flush=True,
        )
    return np.vstack(parts)


def _empty_embedding_result(
    encoder_fn: Callable[[Sequence[str]], np.ndarray] | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return empty ``(review_ids, embeddings)`` arrays without failing on strict encoders."""
    empty_ids = np.array([], dtype=str)
    if encoder_fn is not None:
        try:
            emb = np.asarray(encoder_fn([]), dtype=np.float16)
            if emb.ndim == 2 and emb.shape[0] == 0:
                return empty_ids, emb
        except Exception:
            pass
    return empty_ids, np.zeros((0, 384), dtype=np.float16)


def build_or_load_review_embedding_cache(
    *,
    reviews: pl.DataFrame,
    referenced_review_ids: Sequence[str],
    cache_path: Path,
    model_name: str = DEFAULT_MINILM_MODEL,
    batch_size: int = 256,
    encoder_fn: Callable[[Sequence[str]], np.ndarray] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Encode unique referenced reviews once and cache float16 embeddings in ``cache_path``."""
    unique_ids = sorted(set(referenced_review_ids))
    if not unique_ids:
        return _empty_embedding_result(encoder_fn)

    if cache_path.exists():
        with np.load(cache_path, allow_pickle=False) as loaded:
            cached_model = (
                str(loaded["model_name"].item())
                if "model_name" in loaded.files
                else DEFAULT_MINILM_MODEL
            )
            if cached_model == model_name:
                cached_ids = loaded["review_ids"]
                cached_emb = loaded["embeddings"]
                if len(cached_ids) >= len(unique_ids) and set(unique_ids).issubset(
                    set(cached_ids.tolist())
                ):
                    print(
                        f"  [MiniLM] Loaded cached embeddings from {cache_path} "
                        f"({len(cached_ids):,})",
                        flush=True,
                    )
                    return cached_ids, cached_emb

    id_frame = pl.DataFrame({"review_id": unique_ids}, schema={"review_id": pl.String})
    subset = (
        reviews.select(["review_id", "text"])
        .join(id_frame, on="review_id", how="semi")
        .unique(subset=["review_id"], keep="first")
        .sort("review_id")
    )
    if subset.is_empty():
        return _empty_embedding_result(encoder_fn)
    ordered_ids = subset["review_id"].to_numpy()
    texts = [(t or "").strip() for t in subset["text"].to_list()]

    if encoder_fn is not None:
        emb = np.asarray(encoder_fn(texts), dtype=np.float16)
    else:
        emb = _default_minilm_encoder(texts, model_name=model_name, batch_size=batch_size)

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        cache_path,
        review_ids=ordered_ids.astype(str),
        embeddings=emb,
        model_name=np.array(model_name),
    )
    return ordered_ids.astype(str), emb


def pool_prior_review_embeddings(
    *,
    prior_windows: pl.DataFrame,
    review_ids: np.ndarray,
    embeddings: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Mean-pool L2-normalized embeddings over each anchor's strictly prior ``prior_review_ids``."""
    id_to_idx = {rid: idx for idx, rid in enumerate(review_ids.tolist())}
    n_rows = prior_windows.height
    dim = int(embeddings.shape[1])
    pooled = np.zeros((n_rows, dim), dtype=np.float32)
    has_embed = np.zeros(n_rows, dtype=bool)

    emb_f32 = embeddings.astype(np.float32, copy=False)
    for row_idx, prior_ids in enumerate(prior_windows["prior_review_ids"].to_list()):
        idxs = [id_to_idx[rid] for rid in prior_ids if rid in id_to_idx]
        if not idxs:
            continue
        vec = emb_f32[idxs].mean(axis=0)
        norm = float(np.linalg.norm(vec))
        if norm > 0.0:
            vec /= norm
        pooled[row_idx] = vec
        has_embed[row_idx] = True

    return pooled, has_embed


@dataclass
class EmbeddingOOFStacker:
    """Tier 3: Mean-pooled MiniLM embeddings + business-grouped OOF L2 LogisticRegression."""

    c_reg: float = 1.0
    n_splits: int = 5
    random_state: int = 42

    model_: LogisticRegression | None = None
    base_rate_: float = 0.2
    _empty_corpus_: bool = False

    def fit_transform_oof(
        self,
        *,
        pooled_embeddings: np.ndarray,
        has_embed: np.ndarray,
        y: np.ndarray,
        business_ids: np.ndarray,
    ) -> dict[str, np.ndarray]:
        n_rows = len(y)
        self.base_rate_ = float(np.mean(y)) if n_rows > 0 else 0.2
        self._empty_corpus_ = False
        if not np.any(has_embed):
            self.model_ = None
            self._empty_corpus_ = True
            nan_arr = np.full(n_rows, np.nan, dtype=np.float32)
            print(
                "  [M3] No prior embeddings in Train split; returning all-NaN OOF features.",
                flush=True,
            )
            return {"minilm_oof_prob": nan_arr.copy(), "minilm_oof_logit": nan_arr.copy()}

        oof_prob = np.full(n_rows, np.nan, dtype=np.float32)

        splits = _make_group_splits(business_ids, self.n_splits)
        for fold_idx, (tr_idx, va_idx) in enumerate(splits, start=1):
            tr_mask = tr_idx[has_embed[tr_idx]]
            if len(tr_mask) == 0 or len(np.unique(y[tr_mask])) < 2:
                oof_prob[va_idx] = self.base_rate_
                continue
            clf = LogisticRegression(
                C=self.c_reg,
                max_iter=500,
                solver="lbfgs",
                random_state=self.random_state,
            )
            clf.fit(pooled_embeddings[tr_mask], y[tr_mask])
            oof_prob[va_idx] = clf.predict_proba(pooled_embeddings[va_idx])[:, 1].astype(np.float32)
            print(f"  [M3] Completed OOF fold {fold_idx}/{len(splits)}", flush=True)

        oof_prob[~has_embed] = np.nan
        oof_logit = np.where(
            has_embed, _safe_logit(np.nan_to_num(oof_prob, nan=self.base_rate_)), np.nan
        ).astype(np.float32)

        fit_mask = np.flatnonzero(has_embed)
        self.model_ = LogisticRegression(
            C=self.c_reg,
            max_iter=500,
            solver="lbfgs",
            random_state=self.random_state,
        )
        if len(fit_mask) > 0 and len(np.unique(y[fit_mask])) >= 2:
            self.model_.fit(pooled_embeddings[fit_mask], y[fit_mask])
        else:
            self.model_.fit(pooled_embeddings, y)

        return {"minilm_oof_prob": oof_prob, "minilm_oof_logit": oof_logit}

    def transform(
        self,
        *,
        pooled_embeddings: np.ndarray,
        has_embed: np.ndarray,
    ) -> dict[str, np.ndarray]:
        n_rows = len(has_embed)
        if self._empty_corpus_ or not np.any(has_embed):
            nan_arr = np.full(n_rows, np.nan, dtype=np.float32)
            return {"minilm_oof_prob": nan_arr.copy(), "minilm_oof_logit": nan_arr.copy()}
        if self.model_ is None:
            raise RuntimeError("EmbeddingOOFStacker must be fit before transform().")
        probs = self.model_.predict_proba(pooled_embeddings)[:, 1].astype(np.float32)
        probs[~has_embed] = np.nan
        logits = np.where(
            has_embed, _safe_logit(np.nan_to_num(probs, nan=self.base_rate_)), np.nan
        ).astype(np.float32)
        return {"minilm_oof_prob": probs, "minilm_oof_logit": logits}
