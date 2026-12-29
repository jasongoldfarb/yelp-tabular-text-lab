"""Part 2 model training and scoring benchmark (M0 through M3+).

Trains strictly on Primary Train (Philadelphia 2015-2017) with early stopping on
Primary Val (Philadelphia 2018), scores Val, Test A (Philly 2019), Test B
(Philly 2020-2021), and Test C (Holdout Metro 2019), and exports anonymized
prediction parquet files + SHA-256 manifest + runtime timings.
"""

from __future__ import annotations

import json
import os
import time
from collections.abc import Callable, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

os.environ.setdefault("SKB_DATA_DIRECTORY", "/tmp/skrub_data")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mplcache")

import lightgbm as lgb  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import polars as pl  # noqa: E402
from sklearn.compose import ColumnTransformer  # noqa: E402
from sklearn.impute import SimpleImputer  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402
from sklearn.preprocessing import OneHotEncoder, StandardScaler  # noqa: E402

from yelp_lab.build import parse_metro_spec, sha256_file  # noqa: E402
from yelp_lab.constants import DEFAULT_HOLDOUT_METRO, DEFAULT_PRIMARY_METRO  # noqa: E402
from yelp_lab.point_in_time import MODEL_TABULAR_FEATURES, TEXT_METADATA_FEATURES  # noqa: E402
from yelp_lab.text_features import (  # noqa: E402
    DEFAULT_MINILM_MODEL,
    EmbeddingOOFStacker,
    SkrubSVDEncoder,
    TfidfOOFStacker,
    build_or_load_review_embedding_cache,
    pool_prior_review_embeddings,
)

CATEGORICAL_FEATURES: tuple[str, ...] = ("primary_category", "alcohol", "wifi")
NUMERIC_FEATURES: tuple[str, ...] = tuple(
    col for col in MODEL_TABULAR_FEATURES if col not in CATEGORICAL_FEATURES
)

MODEL_DISPLAY_NAMES: dict[str, str] = {
    "m0": "M0: LogReg (Tabular)",
    "m1": "M1: LightGBM (Tabular)",
    "m1_plus": "M1+: + Text Stats",
    "m2a": "M2a: + TF-IDF OOF",
    "m2b": "M2b: + TF-IDF SVD (skrub)",
    "m3": "M3: + MiniLM OOF",
    "m3_plus": "M3+: Combined (Stats+TF-IDF+MiniLM)",
}


def _to_lgbm_dataframe(
    df: pl.DataFrame,
    cat_maps: dict[str, dict[str, int]],
    extra_cols: dict[str, np.ndarray] | None = None,
) -> pd.DataFrame:
    """Convert Polars feature frame + optional text feature dict into LightGBM-ready DataFrame."""
    data: dict[str, Any] = {}
    for col in NUMERIC_FEATURES:
        arr = df[col].to_numpy()
        if arr.dtype == np.bool_:
            data[col] = arr.astype(np.float32)
        else:
            data[col] = arr.astype(np.float32, copy=False)
    for col in CATEGORICAL_FEATURES:
        mapping = cat_maps[col]
        vals = df[col].to_list()
        codes = np.array(
            [mapping.get(str(v) if v is not None else "", -1) for v in vals], dtype=np.int32
        )
        data[col] = pd.Categorical(codes)
    if extra_cols:
        for col, arr in extra_cols.items():
            data[col] = np.asarray(arr, dtype=np.float32)
    return pd.DataFrame(data)


def _fit_category_maps(train_df: pl.DataFrame) -> dict[str, dict[str, int]]:
    cat_maps: dict[str, dict[str, int]] = {}
    for col in CATEGORICAL_FEATURES:
        uniques = sorted({str(v) for v in train_df[col].to_list() if v is not None})
        cat_maps[col] = {val: idx for idx, val in enumerate(uniques)}
    return cat_maps


def _align_categorical_dtypes(
    train_pd: pd.DataFrame,
    other_pd: pd.DataFrame,
) -> pd.DataFrame:
    out = other_pd.copy()
    for col in CATEGORICAL_FEATURES:
        out[col] = pd.Categorical(out[col], categories=train_pd[col].cat.categories)
    return out


def _make_m0_pipeline(n_train: int, random_state: int = 42) -> Pipeline:
    min_freq = 25 if n_train >= 500 else 1
    pre = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                list(NUMERIC_FEATURES),
            ),
            (
                "cat",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        (
                            "ohe",
                            OneHotEncoder(
                                handle_unknown="ignore",
                                min_frequency=min_freq,
                                sparse_output=True,
                            ),
                        ),
                    ]
                ),
                list(CATEGORICAL_FEATURES),
            ),
        ]
    )
    return Pipeline(
        [
            ("pre", pre),
            (
                "clf",
                LogisticRegression(
                    C=1.0,
                    max_iter=500,
                    solver="lbfgs",
                    random_state=random_state,
                ),
            ),
        ]
    )


def _to_sklearn_dataframe(df: pl.DataFrame) -> pd.DataFrame:
    data: dict[str, Any] = {}
    for col in NUMERIC_FEATURES:
        arr = df[col].to_numpy()
        data[col] = (
            arr.astype(np.float64) if arr.dtype == np.bool_ else arr.astype(np.float64, copy=False)
        )
    for col in CATEGORICAL_FEATURES:
        data[col] = [str(v) if v is not None else "Unknown" for v in df[col].to_list()]
    return pd.DataFrame(data)


def _train_lgbm_model(
    *,
    x_train: pd.DataFrame,
    y_train: np.ndarray,
    x_val: pd.DataFrame,
    y_val: np.ndarray,
    random_state: int = 42,
) -> lgb.LGBMClassifier:
    n_train = len(y_train)
    if n_train < 200:
        params: dict[str, Any] = {
            "n_estimators": 50,
            "learning_rate": 0.1,
            "num_leaves": 7,
            "min_child_samples": 2,
            "subsample": 1.0,
            "colsample_bytree": 1.0,
            "random_state": random_state,
            "n_jobs": -1,
            "verbose": -1,
        }
        stopping = 10
    else:
        params = {
            "n_estimators": 1500,
            "learning_rate": 0.05,
            "num_leaves": 63,
            "min_child_samples": 50,
            "subsample": 0.8,
            "subsample_freq": 1,
            "colsample_bytree": 0.8,
            "random_state": random_state,
            "n_jobs": -1,
            "verbose": -1,
        }
        stopping = 50

    clf = lgb.LGBMClassifier(**params)
    clf.fit(
        x_train,
        y_train,
        eval_X=x_val,
        eval_y=y_val,
        eval_metric="binary_logloss",
        categorical_feature=list(CATEGORICAL_FEATURES),
        callbacks=[lgb.early_stopping(stopping_rounds=stopping, verbose=False)],
    )
    return clf


def _collect_feature_importance(
    model: lgb.LGBMClassifier, model_key: str, top_k: int = 20
) -> list[dict[str, Any]]:
    gains = model.booster_.feature_importance(importance_type="gain")
    names = model.booster_.feature_name()
    total_gain = float(np.sum(gains)) or 1.0
    order = np.argsort(gains)[::-1][:top_k]
    rows: list[dict[str, Any]] = []
    for rank, idx in enumerate(order, start=1):
        rows.append(
            {
                "model": model_key,
                "rank": rank,
                "feature": str(names[idx]),
                "gain": round(float(gains[idx]), 2),
                "gain_share": round(float(gains[idx]) / total_gain, 4),
            }
        )
    return rows


def run_benchmark(
    *,
    data_dir: Path,
    out_dir: Path,
    results_dir: Path,
    primary_metro: str = DEFAULT_PRIMARY_METRO,
    holdout_metro: str = DEFAULT_HOLDOUT_METRO,
    with_embeddings: bool = True,
    minilm_model_name: str = DEFAULT_MINILM_MODEL,
    encoder_fn: Callable[[Sequence[str]], np.ndarray] | None = None,
    random_state: int = 42,
) -> dict[str, Any]:
    """Train M0-M3+ on primary Train and export anonymized predictions for Val/Test A/B/C."""
    out_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    primary_spec = parse_metro_spec(primary_metro, role="primary")
    holdout_spec = parse_metro_spec(holdout_metro, role="holdout")
    phl_dir = data_dir / primary_spec.slug
    tpa_dir = data_dir / holdout_spec.slug

    print("Loading local parquet tables...", flush=True)
    phl_mod = pl.read_parquet(phl_dir / "modeling_features.parquet")
    phl_txt = pl.read_parquet(phl_dir / "prior_texts.parquet")
    phl_rev = pl.read_parquet(phl_dir / "reviews.parquet").select(["review_id", "text"])
    phl_tip = pl.read_parquet(phl_dir / "tips.parquet").select(["tip_id", "text"])

    tpa_mod = pl.read_parquet(tpa_dir / "modeling_features.parquet")
    tpa_txt = pl.read_parquet(tpa_dir / "prior_texts.parquet")
    tpa_rev = pl.read_parquet(tpa_dir / "reviews.parquet").select(["review_id", "text"])
    tpa_tip = pl.read_parquet(tpa_dir / "tips.parquet").select(["tip_id", "text"])

    splits_mod: dict[str, pl.DataFrame] = {
        "train": phl_mod.filter(pl.col("split") == "train").sort(["review_ts", "review_id"]),
        "val": phl_mod.filter(pl.col("split") == "val").sort(["review_ts", "review_id"]),
        "test_a": phl_mod.filter(pl.col("split") == "test_a").sort(["review_ts", "review_id"]),
        "test_b": phl_mod.filter(pl.col("split") == "test_b").sort(["review_ts", "review_id"]),
        "test_c": tpa_mod.filter(pl.col("split") == "test_c").sort(["review_ts", "review_id"]),
    }

    splits_txt: dict[str, pl.DataFrame] = {}
    for split_name, mod_df in splits_mod.items():
        src_txt = tpa_txt if split_name == "test_c" else phl_txt
        aligned = mod_df.select(["review_id"]).join(
            src_txt.drop(["business_id", "review_ts"]), on="review_id", how="left"
        )
        assert aligned.height == mod_df.height
        splits_txt[split_name] = aligned

    y_by_split = {k: df["target_neg"].to_numpy().astype(np.int32) for k, df in splits_mod.items()}
    train_biz_ids = splits_mod["train"]["business_id"].to_numpy()
    eval_splits = ("val", "test_a", "test_b", "test_c")

    pred_cols_by_split: dict[str, dict[str, np.ndarray]] = {s: {} for s in eval_splits}
    timings: dict[str, dict[str, float]] = {}

    # --- M0: Tabular L2 LogisticRegression ---
    print("[M0] Training L2 LogisticRegression baseline...", flush=True)
    t0 = time.perf_counter()
    m0 = _make_m0_pipeline(splits_mod["train"].height, random_state=random_state)
    x_tr_sk = _to_sklearn_dataframe(splits_mod["train"])
    m0.fit(x_tr_sk, y_by_split["train"])
    m0_train_sec = time.perf_counter() - t0
    for s in eval_splits:
        pred_cols_by_split[s]["prob_m0"] = m0.predict_proba(_to_sklearn_dataframe(splits_mod[s]))[
            :, 1
        ].astype(np.float32)
    timings["m0"] = {"feature_seconds": 0.0, "train_seconds": round(m0_train_sec, 2)}

    # --- M1: Tabular LightGBM Baseline ---
    print("[M1] Training tabular LightGBM baseline...", flush=True)
    cat_maps = _fit_category_maps(splits_mod["train"])
    t0 = time.perf_counter()
    x_tr_base = _to_lgbm_dataframe(splits_mod["train"], cat_maps)
    x_eval_base = {
        s: _align_categorical_dtypes(x_tr_base, _to_lgbm_dataframe(splits_mod[s], cat_maps))
        for s in eval_splits
    }
    m1 = _train_lgbm_model(
        x_train=x_tr_base,
        y_train=y_by_split["train"],
        x_val=x_eval_base["val"],
        y_val=y_by_split["val"],
        random_state=random_state,
    )
    m1_train_sec = time.perf_counter() - t0
    for s in eval_splits:
        pred_cols_by_split[s]["prob_m1"] = m1.predict_proba(x_eval_base[s])[:, 1].astype(np.float32)
    timings["m1"] = {"feature_seconds": 0.0, "train_seconds": round(m1_train_sec, 2)}
    importance_rows = _collect_feature_importance(m1, "m1", top_k=20)

    def _extract_stats_dict(txt_df: pl.DataFrame) -> dict[str, np.ndarray]:
        out: dict[str, np.ndarray] = {}
        for col in TEXT_METADATA_FEATURES:
            arr = txt_df[col].to_numpy()
            out[col] = (
                arr.astype(np.float32)
                if arr.dtype == np.bool_
                else arr.astype(np.float32, copy=False)
            )
        return out

    # --- M1+: Tabular + Zero-NLP Text Metadata Stats ---
    print("[M1+] Training LightGBM + zero-NLP text metadata stats...", flush=True)
    t0 = time.perf_counter()
    stats_by_split = {s: _extract_stats_dict(splits_txt[s]) for s in ("train", *eval_splits)}
    stats_feat_sec = time.perf_counter() - t0
    t1 = time.perf_counter()
    x_tr_m1p = pd.concat([x_tr_base, pd.DataFrame(stats_by_split["train"])], axis=1)
    x_eval_m1p = {
        s: pd.concat([x_eval_base[s], pd.DataFrame(stats_by_split[s])], axis=1) for s in eval_splits
    }
    m1p = _train_lgbm_model(
        x_train=x_tr_m1p,
        y_train=y_by_split["train"],
        x_val=x_eval_m1p["val"],
        y_val=y_by_split["val"],
        random_state=random_state,
    )
    m1p_train_sec = time.perf_counter() - t1
    for s in eval_splits:
        pred_cols_by_split[s]["prob_m1_plus"] = m1p.predict_proba(x_eval_m1p[s])[:, 1].astype(
            np.float32
        )
    timings["m1_plus"] = {
        "feature_seconds": round(stats_feat_sec, 2),
        "train_seconds": round(m1p_train_sec, 2),
    }

    # --- M2a: Tabular + TF-IDF (1-2g) GroupKFold OOF Stack ---
    print("[M2a] Fitting TF-IDF (1-2g) + 5-fold GroupKFold OOF linear stack...", flush=True)
    t0 = time.perf_counter()
    tfidf_stacker = TfidfOOFStacker(random_state=random_state)
    tfidf_by_split: dict[str, dict[str, np.ndarray]] = {
        "train": tfidf_stacker.fit_transform_oof(
            prior_windows=splits_txt["train"],
            reviews=phl_rev,
            tips=phl_tip,
            y=y_by_split["train"],
            business_ids=train_biz_ids,
        )
    }
    for s in eval_splits:
        tfidf_by_split[s] = tfidf_stacker.transform(
            prior_windows=splits_txt[s],
            reviews=tpa_rev if s == "test_c" else phl_rev,
            tips=tpa_tip if s == "test_c" else phl_tip,
        )
    tfidf_feat_sec = time.perf_counter() - t0
    top_terms_df = tfidf_stacker.extract_top_terms(top_k=20)
    top_terms_df.write_csv(results_dir / "top_text_signals.csv")

    t1 = time.perf_counter()
    x_tr_m2a = pd.concat([x_tr_base, pd.DataFrame(tfidf_by_split["train"])], axis=1)
    x_eval_m2a = {
        s: pd.concat([x_eval_base[s], pd.DataFrame(tfidf_by_split[s])], axis=1) for s in eval_splits
    }
    m2a = _train_lgbm_model(
        x_train=x_tr_m2a,
        y_train=y_by_split["train"],
        x_val=x_eval_m2a["val"],
        y_val=y_by_split["val"],
        random_state=random_state,
    )
    m2a_train_sec = time.perf_counter() - t1
    for s in eval_splits:
        pred_cols_by_split[s]["prob_m2a"] = m2a.predict_proba(x_eval_m2a[s])[:, 1].astype(
            np.float32
        )
    timings["m2a"] = {
        "feature_seconds": round(tfidf_feat_sec, 2),
        "train_seconds": round(m2a_train_sec, 2),
    }
    importance_rows.extend(_collect_feature_importance(m2a, "m2a", top_k=20))

    # --- M2b: Tabular + skrub.StringEncoder (TF-IDF word 1-2g + 30d SVD) ---
    print("[M2b] Fitting skrub.StringEncoder (TF-IDF + 30d SVD)...", flush=True)
    t0 = time.perf_counter()
    svd_encoder = SkrubSVDEncoder(random_state=random_state)
    svd_by_split: dict[str, dict[str, np.ndarray]] = {
        "train": svd_encoder.fit_transform(
            prior_windows=splits_txt["train"],
            reviews=phl_rev,
            tips=phl_tip,
        )
    }
    for s in eval_splits:
        svd_by_split[s] = svd_encoder.transform(
            prior_windows=splits_txt[s],
            reviews=tpa_rev if s == "test_c" else phl_rev,
            tips=tpa_tip if s == "test_c" else phl_tip,
        )
    svd_feat_sec = time.perf_counter() - t0
    t1 = time.perf_counter()
    x_tr_m2b = pd.concat([x_tr_base, pd.DataFrame(svd_by_split["train"])], axis=1)
    x_eval_m2b = {
        s: pd.concat([x_eval_base[s], pd.DataFrame(svd_by_split[s])], axis=1) for s in eval_splits
    }
    m2b = _train_lgbm_model(
        x_train=x_tr_m2b,
        y_train=y_by_split["train"],
        x_val=x_eval_m2b["val"],
        y_val=y_by_split["val"],
        random_state=random_state,
    )
    m2b_train_sec = time.perf_counter() - t1
    for s in eval_splits:
        pred_cols_by_split[s]["prob_m2b"] = m2b.predict_proba(x_eval_m2b[s])[:, 1].astype(
            np.float32
        )
    timings["m2b"] = {
        "feature_seconds": round(svd_feat_sec, 2),
        "train_seconds": round(m2b_train_sec, 2),
    }

    # --- M3 & M3+: all-MiniLM-L6-v2 Dense Sentence Embeddings ---
    if with_embeddings:
        print("[M3] Building/loading all-MiniLM-L6-v2 review embedding caches...", flush=True)
        t0 = time.perf_counter()
        emb_dir = data_dir / "embeddings"

        phl_ref_ids = (
            pl.concat(
                [
                    splits_txt[s].select(pl.col("prior_review_ids").explode())
                    for s in ("train", "val", "test_a", "test_b")
                ]
            )
            .drop_nulls()
            .unique()
            .to_series()
            .to_list()
        )
        tpa_ref_ids = (
            splits_txt["test_c"]
            .select(pl.col("prior_review_ids").explode())
            .drop_nulls()
            .unique()
            .to_series()
            .to_list()
        )

        phl_emb_ids, phl_emb_mat = build_or_load_review_embedding_cache(
            reviews=phl_rev,
            referenced_review_ids=phl_ref_ids,
            cache_path=emb_dir / f"{primary_spec.slug}_minilm.npz",
            model_name=minilm_model_name,
            encoder_fn=encoder_fn,
        )
        tpa_emb_ids, tpa_emb_mat = build_or_load_review_embedding_cache(
            reviews=tpa_rev,
            referenced_review_ids=tpa_ref_ids,
            cache_path=emb_dir / f"{holdout_spec.slug}_minilm.npz",
            model_name=minilm_model_name,
            encoder_fn=encoder_fn,
        )

        pooled_tr, has_tr = pool_prior_review_embeddings(
            prior_windows=splits_txt["train"],
            review_ids=phl_emb_ids,
            embeddings=phl_emb_mat,
        )
        emb_stacker = EmbeddingOOFStacker(random_state=random_state)
        minilm_by_split: dict[str, dict[str, np.ndarray]] = {
            "train": emb_stacker.fit_transform_oof(
                pooled_embeddings=pooled_tr,
                has_embed=has_tr,
                y=y_by_split["train"],
                business_ids=train_biz_ids,
            )
        }
        for s in eval_splits:
            ids_arr = tpa_emb_ids if s == "test_c" else phl_emb_ids
            mat_arr = tpa_emb_mat if s == "test_c" else phl_emb_mat
            pooled_s, has_s = pool_prior_review_embeddings(
                prior_windows=splits_txt[s],
                review_ids=ids_arr,
                embeddings=mat_arr,
            )
            minilm_by_split[s] = emb_stacker.transform(pooled_embeddings=pooled_s, has_embed=has_s)
        minilm_feat_sec = time.perf_counter() - t0

        t1 = time.perf_counter()
        x_tr_m3 = pd.concat([x_tr_base, pd.DataFrame(minilm_by_split["train"])], axis=1)
        x_eval_m3 = {
            s: pd.concat([x_eval_base[s], pd.DataFrame(minilm_by_split[s])], axis=1)
            for s in eval_splits
        }
        m3 = _train_lgbm_model(
            x_train=x_tr_m3,
            y_train=y_by_split["train"],
            x_val=x_eval_m3["val"],
            y_val=y_by_split["val"],
            random_state=random_state,
        )
        m3_train_sec = time.perf_counter() - t1
        for s in eval_splits:
            pred_cols_by_split[s]["prob_m3"] = m3.predict_proba(x_eval_m3[s])[:, 1].astype(
                np.float32
            )
        timings["m3"] = {
            "feature_seconds": round(minilm_feat_sec, 2),
            "train_seconds": round(m3_train_sec, 2),
        }
        importance_rows.extend(_collect_feature_importance(m3, "m3", top_k=20))

        # --- M3+: Combined Check (Tabular + Stats + TF-IDF OOF + MiniLM OOF) ---
        print("[M3+] Training combined LightGBM (Stats + TF-IDF OOF + MiniLM OOF)...", flush=True)
        t1 = time.perf_counter()
        x_tr_m3p = pd.concat(
            [
                x_tr_base,
                pd.DataFrame(stats_by_split["train"]),
                pd.DataFrame(tfidf_by_split["train"]),
                pd.DataFrame(minilm_by_split["train"]),
            ],
            axis=1,
        )
        x_eval_m3p = {
            s: pd.concat(
                [
                    x_eval_base[s],
                    pd.DataFrame(stats_by_split[s]),
                    pd.DataFrame(tfidf_by_split[s]),
                    pd.DataFrame(minilm_by_split[s]),
                ],
                axis=1,
            )
            for s in eval_splits
        }
        m3p = _train_lgbm_model(
            x_train=x_tr_m3p,
            y_train=y_by_split["train"],
            x_val=x_eval_m3p["val"],
            y_val=y_by_split["val"],
            random_state=random_state,
        )
        m3p_train_sec = time.perf_counter() - t1
        for s in eval_splits:
            pred_cols_by_split[s]["prob_m3_plus"] = m3p.predict_proba(x_eval_m3p[s])[:, 1].astype(
                np.float32
            )
        timings["m3_plus"] = {
            "feature_seconds": round(stats_feat_sec + tfidf_feat_sec + minilm_feat_sec, 2),
            "train_seconds": round(m3p_train_sec, 2),
        }
        importance_rows.extend(_collect_feature_importance(m3p, "m3_plus", top_k=20))

    pl.DataFrame(importance_rows).write_csv(results_dir / "ablation_feature_importance.csv")

    # Export anonymized local prediction tables with SHA-256 hashes
    pred_hashes: dict[str, str] = {}
    for s in eval_splits:
        base_meta = splits_mod[s].select(
            [
                "review_id",
                "business_id",
                "split",
                "target_neg",
                "biz_history_bucket",
                "is_cold_start_user",
            ]
        )
        prob_df = pl.DataFrame(pred_cols_by_split[s])
        out_df = pl.concat([base_meta, prob_df], how="horizontal")
        filename = f"{s}_predictions.parquet"
        dest = out_dir / filename
        out_df.write_parquet(dest)
        pred_hashes[filename] = sha256_file(dest)

    manifest = {
        "schema_version": "1.0",
        "built_at_utc": datetime.now(timezone.utc).isoformat(),
        "primary_metro": primary_spec.city,
        "holdout_metro": holdout_spec.city,
        "with_embeddings": with_embeddings,
        "minilm_model": minilm_model_name if with_embeddings else None,
        "models": list(timings.keys()),
        "timings_seconds": timings,
        "files_sha256": pred_hashes,
        "row_counts": {s: splits_mod[s].height for s in ("train", *eval_splits)},
    }
    manifest_path = out_dir / "runtime_and_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return manifest
