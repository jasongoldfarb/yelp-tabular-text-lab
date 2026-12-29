"""Tests for Part 2 text fit-boundaries, GroupKFold integrity, and synthetic M0-M3+ benchmark."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import polars as pl

from yelp_lab.benchmark import run_benchmark
from yelp_lab.build import build_metro_datasets
from yelp_lab.constants import FORBIDDEN_AGGREGATE_COLUMNS
from yelp_lab.text_features import (
    EmbeddingOOFStacker,
    SkrubSVDEncoder,
    TfidfOOFStacker,
    _make_group_splits,
    build_or_load_review_embedding_cache,
    pool_prior_review_embeddings,
)


def _mock_encoder(texts: Sequence[str], dim: int = 8) -> np.ndarray:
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


def test_group_kfold_has_zero_business_overlap() -> None:
    biz = np.array(["b1", "b1", "b2", "b2", "b3", "b3", "b4", "b4", "b5", "b5"])
    splits = _make_group_splits(biz, n_splits=5)
    assert len(splits) == 5
    for tr_idx, va_idx in splits:
        assert set(biz[tr_idx]).isdisjoint(set(biz[va_idx]))


def test_text_transformers_fit_boundary_bitwise_invariant(
    synthetic_raw_dir: Path, tmp_path: Path
) -> None:
    """Mutating Val/Test/Holdout review text must not alter Train OOF features or fitted vocabs."""
    data_dir = tmp_path / "local"
    build_metro_datasets(synthetic_raw_dir, data_dir, "Philadelphia", "Tampa")

    phl_dir = data_dir / "philadelphia"
    phl_mod = pl.read_parquet(phl_dir / "modeling_features.parquet")
    phl_txt = pl.read_parquet(phl_dir / "prior_texts.parquet")
    phl_rev = pl.read_parquet(phl_dir / "reviews.parquet").select(["review_id", "text"])
    phl_tip = pl.read_parquet(phl_dir / "tips.parquet").select(["tip_id", "text"])

    train_mod = phl_mod.filter(pl.col("split") == "train").sort(["review_ts", "review_id"])
    train_txt = train_mod.select(["review_id"]).join(
        phl_txt.drop(["business_id", "review_ts"]), on="review_id", how="left"
    )
    train_y = train_mod["target_neg"].to_numpy().astype(np.int32)
    train_biz = train_mod["business_id"].to_numpy()

    # Mutate ONLY non-train reviews that are NOT referenced in train priors
    train_prior_ids = set(
        train_txt.select(pl.col("prior_review_ids").explode()).drop_nulls().to_series().to_list()
    )
    non_train_only_ids = (
        phl_mod.filter(pl.col("split").is_in(["val", "test_a", "test_b"]))
        .filter(~pl.col("review_id").is_in(list(train_prior_ids)))["review_id"]
        .to_list()
    )
    assert len(non_train_only_ids) > 0

    mutated_rev = phl_rev.with_columns(
        pl.when(pl.col("review_id").is_in(non_train_only_ids))
        .then(pl.lit("COMPLETELY UNSEEN FUTURE VOCABULARY XYZZYPLUGH FOOBARQUX"))
        .otherwise(pl.col("text"))
        .alias("text")
    )

    # 1. TF-IDF OOF Stacker invariance
    st_a = TfidfOOFStacker(n_splits=3, random_state=42)
    oof_a = st_a.fit_transform_oof(
        prior_windows=train_txt, reviews=phl_rev, tips=phl_tip, y=train_y, business_ids=train_biz
    )
    st_b = TfidfOOFStacker(n_splits=3, random_state=42)
    oof_b = st_b.fit_transform_oof(
        prior_windows=train_txt,
        reviews=mutated_rev,
        tips=phl_tip,
        y=train_y,
        business_ids=train_biz,
    )
    assert st_a.vectorizer_.vocabulary_ == st_b.vectorizer_.vocabulary_
    assert "xyzzyplugh" not in st_a.vectorizer_.vocabulary_
    np.testing.assert_array_equal(st_a.model_.coef_, st_b.model_.coef_)
    np.testing.assert_array_equal(oof_a["tfidf_oof_prob"], oof_b["tfidf_oof_prob"])
    np.testing.assert_array_equal(oof_a["tfidf_oof_logit"], oof_b["tfidf_oof_logit"])

    # 2. skrub.StringEncoder SVD invariance
    svd_a = SkrubSVDEncoder(n_components=4, random_state=42)
    out_svd_a = svd_a.fit_transform(prior_windows=train_txt, reviews=phl_rev, tips=phl_tip)
    svd_b = SkrubSVDEncoder(n_components=4, random_state=42)
    out_svd_b = svd_b.fit_transform(prior_windows=train_txt, reviews=mutated_rev, tips=phl_tip)
    assert set(out_svd_a.keys()) == set(out_svd_b.keys())
    for col in out_svd_a:
        np.testing.assert_array_equal(out_svd_a[col], out_svd_b[col])

    # 3. Embedding cache + mean-pool + OOF Stacker invariance
    ref_list = sorted(train_prior_ids)
    ids_a, emb_a = build_or_load_review_embedding_cache(
        reviews=phl_rev,
        referenced_review_ids=ref_list,
        cache_path=tmp_path / "emb_a.npz",
        encoder_fn=_mock_encoder,
    )
    ids_b, emb_b = build_or_load_review_embedding_cache(
        reviews=mutated_rev,
        referenced_review_ids=ref_list,
        cache_path=tmp_path / "emb_b.npz",
        encoder_fn=_mock_encoder,
    )
    pool_a, has_a = pool_prior_review_embeddings(
        prior_windows=train_txt, review_ids=ids_a, embeddings=emb_a
    )
    pool_b, has_b = pool_prior_review_embeddings(
        prior_windows=train_txt, review_ids=ids_b, embeddings=emb_b
    )
    np.testing.assert_array_equal(has_a, has_b)
    np.testing.assert_array_equal(pool_a, pool_b)

    emb_st_a = EmbeddingOOFStacker(n_splits=3, random_state=42)
    e_oof_a = emb_st_a.fit_transform_oof(
        pooled_embeddings=pool_a, has_embed=has_a, y=train_y, business_ids=train_biz
    )
    emb_st_b = EmbeddingOOFStacker(n_splits=3, random_state=42)
    e_oof_b = emb_st_b.fit_transform_oof(
        pooled_embeddings=pool_b, has_embed=has_b, y=train_y, business_ids=train_biz
    )
    np.testing.assert_array_equal(e_oof_a["minilm_oof_prob"], e_oof_b["minilm_oof_prob"])
    np.testing.assert_array_equal(e_oof_a["minilm_oof_logit"], e_oof_b["minilm_oof_logit"])


def test_benchmark_end_to_end_on_synthetic(synthetic_raw_dir: Path, tmp_path: Path) -> None:
    data_dir = tmp_path / "local"
    pred_dir = tmp_path / "preds"
    results_dir = tmp_path / "results_part2"
    build_metro_datasets(synthetic_raw_dir, data_dir, "Philadelphia", "Tampa")

    manifest = run_benchmark(
        data_dir=data_dir,
        out_dir=pred_dir,
        results_dir=results_dir,
        primary_metro="Philadelphia",
        holdout_metro="Tampa",
        with_embeddings=True,
        encoder_fn=_mock_encoder,
    )

    assert manifest["models"] == ["m0", "m1", "m1_plus", "m2a", "m2b", "m3", "m3_plus"]
    for split_name in ("val", "test_a", "test_b", "test_c"):
        path = pred_dir / f"{split_name}_predictions.parquet"
        assert path.exists()
        df = pl.read_parquet(path)
        assert df.height > 0
        for m in manifest["models"]:
            probs = df[f"prob_{m}"].to_numpy()
            assert np.all(np.isfinite(probs))
            assert np.all((probs >= 0.0) & (probs <= 1.0))

    assert (pred_dir / "runtime_and_manifest.json").exists()
    manifest_disk = json.loads((pred_dir / "runtime_and_manifest.json").read_text(encoding="utf-8"))
    assert len(manifest_disk["files_sha256"]) == 4

    for csv_name in ("top_text_signals.csv", "ablation_feature_importance.csv"):
        csv_path = results_dir / csv_name
        assert csv_path.exists()
        df_csv = pl.read_csv(csv_path)
        assert df_csv.height > 0
        assert {c.lower() for c in df_csv.columns}.isdisjoint(FORBIDDEN_AGGREGATE_COLUMNS)
