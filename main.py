"""
main.py — Legal NLP Pipeline Orchestrator
==========================================
Runs the full pipeline end-to-end:
  1. ETL  (JSON → clean_data.csv + unknown_case_data.csv)
  2. EDA  (distribution plots saved to output/plots/)
  3. Feature encoding
  4. Model training & comparison (3 models × 3 targets)
  5. Best model saved + actual-vs-predicted CSVs
  6. SHAP / feature importance
  7. Time-series analysis + forecasting
  8. RAG vectorstore build (optional)

Usage
-----
  python main.py               # full pipeline
  python main.py --skip-etl    # skip ETL, load from output/clean_data.csv
  python main.py --etl-only    # run ETL only
  python main.py --no-rag      # skip RAG vectorstore build
"""

import argparse
import sys
import json
import pandas as pd
from pathlib import Path

# ── Project root on path ──────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from config import OUTPUT_DIR, REPORT_DIR, MODEL_DIR, PLOT_DIR
from utils.logger import get_logger

logger = get_logger("main", "pipeline.log")


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description="Legal NLP Pipeline")
    p.add_argument("--skip-etl",  action="store_true", help="Load clean_data.csv, skip ETL")
    p.add_argument("--etl-only",  action="store_true", help="Run ETL only, then exit")
    p.add_argument("--no-rag",    action="store_true", help="Skip RAG vectorstore build")
    p.add_argument("--no-shap",   action="store_true", help="Skip SHAP explainability")
    p.add_argument("--force-etl", action="store_true", help="Force re-run ETL (ignore checkpoint)")
    return p.parse_args()


# ─────────────────────────────────────────────────────────────────────────────
# STEP 1 — ETL
# ─────────────────────────────────────────────────────────────────────────────

def run_etl(force: bool = False) -> tuple[pd.DataFrame, pd.DataFrame]:
    logger.info("=" * 60)
    logger.info("STEP 1 — ETL Pipeline")
    logger.info("=" * 60)
    from pipeline.etl_pipeline import ETLPipeline
    etl = ETLPipeline()
    return etl.run(force_rerun=force)


def load_clean_data() -> pd.DataFrame:
    path = OUTPUT_DIR / "clean_data.csv"
    if not path.exists():
        raise FileNotFoundError(
            f"clean_data.csv not found at {path}. Run without --skip-etl first."
        )
    logger.info("Loading clean_data.csv (%s)", path)
    return pd.read_csv(path, low_memory=False)


# ─────────────────────────────────────────────────────────────────────────────
# STEP 2 — EDA
# ─────────────────────────────────────────────────────────────────────────────

def run_eda(df: pd.DataFrame):
    logger.info("=" * 60)
    logger.info("STEP 2 — EDA / Distribution Plots")
    logger.info("=" * 60)
    from visualization.distribution_plots import run_all_eda
    run_all_eda(df)


# ─────────────────────────────────────────────────────────────────────────────
# STEP 3 — Feature Encoding
# ─────────────────────────────────────────────────────────────────────────────

def run_encoding(df: pd.DataFrame):
    """
    Fix 4: compute feature matrices ONCE and reuse across all 3 targets.
    Previously: encoder.transform() called 15 times (9 split + 6 prediction).
    Now: called exactly 4 times (train/val/test/full), shared across all targets.
    """
    logger.info("=" * 60)
    logger.info("STEP 3 — Feature Encoding (matrices computed once)")
    logger.info("=" * 60)
    from preprocessing.encoder  import FeatureEncoder
    from preprocessing.splitter import DataSplitter

    target_cols = ["Case_Type_Mapped", "Sub_Type_Mapped", "Verdict_Mapped"]

    # ── 1. Fit TF-IDF + court encoder on FULL clean dataset ──────────
    enc = FeatureEncoder()
    enc.fit_transform(df)           # fits vocabularies; result discarded (we split below)
    enc.fit_labels(df, target_cols)
    enc.save()
    logger.info("Encoder fitted and saved.")

    # ── 2. Build ONE consistent train/val/test split ──────────────────
    # Stratify on Case_Type_Mapped (most balanced); same rows used for all 3 targets.
    from preprocessing.splitter import DataSplitter
    splitter = DataSplitter()
    train_df, val_df, test_df = splitter.split(df, stratify_col="Case_Type_Mapped")

    # ── 3. Transform each split ONCE — reused by all 3 target trainers ─
    logger.info("Transforming train/val/test/full matrices (4 transforms total)…")
    X_train = enc.transform(train_df)
    X_val   = enc.transform(val_df)
    X_test  = enc.transform(test_df)
    X_full  = enc.transform(df)        # for save_predictions on full dataset
    logger.info("Feature matrix shapes — train:%s  val:%s  test:%s  full:%s",
                X_train.shape, X_val.shape, X_test.shape, X_full.shape)

    # ── 4. Encode labels for each target ─────────────────────────────
    y = {}
    for col in target_cols:
        y[col] = {
            "train": enc.encode_labels(train_df, col),
            "val":   enc.encode_labels(val_df,   col),
            "test":  enc.encode_labels(test_df,  col),
            "full":  enc.encode_labels(df,       col),
        }
    matrices = {
        "X_train": X_train, "X_val": X_val,
        "X_test":  X_test,  "X_full": X_full,
    }
    dfs = {"train": train_df, "val": val_df, "test": test_df, "full": df}
    return enc, matrices, y, dfs


# ========================
# STEP 4 — Model Training
# ========================

def run_modeling(df: pd.DataFrame, enc, matrices: dict, y: dict, dfs: dict) -> dict:
    """
    All 3 targets share the same feature matrices.
    """
    logger.info("=" * 60)
    logger.info("STEP 4 — Model Training & Comparison (matrices pre-computed)")
    logger.info("=" * 60)

    from modeling.case_classifier    import CaseTypeClassifierML
    from modeling.subtype_classifier import SubTypeClassifierML
    from modeling.verdict_predictor  import VerdictPredictor
    from modeling.trainer            import ModelTrainer
    from evaluation.class_balance    import ClassBalanceAnalyzer
    from visualization.confusion_matrix import plot_confusion_matrix

    balancer = ClassBalanceAnalyzer()
    best_models: dict[str, tuple[str, object]] = {}

    # Unpack shared matrices (computed once in run_encoding)
    X_train = matrices["X_train"]
    X_val   = matrices["X_val"]
    X_test  = matrices["X_test"]
    X_full  = matrices["X_full"]
    train_df = dfs["train"]
    val_df   = dfs["val"]
    test_df  = dfs["test"]

    configs = [
        ("Case_Type_Mapped", CaseTypeClassifierML, "case_type"),
        ("Sub_Type_Mapped",  SubTypeClassifierML,  "sub_type"),
        ("Verdict_Mapped",   VerdictPredictor,     "verdict"),
    ]

    for target_col, ModelClass, tag in configs:
        logger.info("── Target: %s ──", target_col)

        # Labels already encoded per-split — no transform() call here
        y_train = y[target_col]["train"]
        y_val   = y[target_col]["val"]
        y_test  = y[target_col]["test"]

        # Class balance report
        ir = balancer.analyze(df, target_col)["imbalance_ratio"]
        logger.info("Imbalance ratio for %s: %.1f  → %s",
                    target_col, ir, balancer.recommend_strategy(ir))

        # Build model instances
        clf_builder = ModelClass()
        if tag == "case_type":
            models = clf_builder.build_all(y_train)
        else:
            models = clf_builder.build_all()

        # Train + compare on shared matrices
        trainer     = ModelTrainer(target_col)
        label_names = list(enc.label_encoders[target_col].classes_)

        best_name, best_pipe, test_results = trainer.train_compare(
            models, X_train, y_train, X_val, y_val, X_test, y_test,
            label_names=label_names,
        )

        # Save best model
        clf_builder.set_best(best_name, best_pipe)
        clf_builder.save_best()

        # Confusion matrix
        plot_confusion_matrix(
            test_results["confusion_matrix"],
            label_names=label_names,
            target_name=target_col,
            model_name=best_name,
        )

        # Actual vs predicted — pass pre-computed X matrices (no re-transform)
        trainer.save_predictions(test_df, X_test, best_pipe, suffix="test")
        trainer.save_predictions(df,      X_full, best_pipe, suffix="full")

        best_models[target_col] = (best_name, best_pipe)

    return best_models


# ─────────────────────────────────────────────────────────────────────────────
# STEP 5 — Explainability
# ─────────────────────────────────────────────────────────────────────────────

def run_explainability(best_models: dict, enc, df: pd.DataFrame,
                       skip_shap: bool, matrices: dict | None = None):
    logger.info("=" * 60)
    logger.info("STEP 5 — Explainability (Feature Importance + SHAP)")
    logger.info("=" * 60)
    from explainability.model_interpretation import ModelInterpreter

    # Reuse pre-computed full matrix if available; otherwise transform a sample
    if matrices is not None and "X_full" in matrices:
        X_sample = matrices["X_full"][:500]
    else:
        X_sample = enc.transform(df.head(500))

    feature_names = (
        enc.tfidf.get_feature_names_out().tolist()
        + ["Court_Encoded", "Num_Citations"]
    )

    interp = ModelInterpreter()
    if skip_shap:
        from explainability.feature_importance import FeatureImportanceAnalyzer
        fi = FeatureImportanceAnalyzer()
        for target, (_, pipe) in best_models.items():
            fi.analyze(pipe, feature_names, target_name=target)
    else:
        interp.run_all(best_models, X_sample, feature_names)


# ─────────────────────────────────────────────────────────────────────────────
# STEP 6 — Time Series
# ─────────────────────────────────────────────────────────────────────────────

def run_time_series(df: pd.DataFrame):
    logger.info("=" * 60)
    logger.info("STEP 6 — Time Series Analysis & Forecasting")
    logger.info("=" * 60)
    from time_series.trend_analysis    import TrendAnalyzer
    from time_series.yearly_statistics import YearlyStatistics
    from time_series.forecasting       import LegalForecaster
    from time_series.visualization     import plot_annual_volume

    analyzer = TrendAnalyzer(df)
    analyzer.run_all()

    stats = YearlyStatistics(df).compute()
    if not stats.empty:
        logger.info("Yearly statistics:\n%s", stats.tail(5).to_string())

    annual = df[df["Year_Numeric"].notna()].groupby("Year_Numeric").size()
    if not annual.empty:
        plot_annual_volume(annual)

    forecaster = LegalForecaster(df)
    fc_results = forecaster.run_all()

    # Save combined forecast
    fc_path = REPORT_DIR / "ts_forecast_summary.json"
    with open(fc_path, "w") as f:
        json.dump(fc_results, f, indent=2, default=str)
    logger.info("Forecast summary → %s", fc_path)


# ─────────────────────────────────────────────────────────────────────────────
# STEP 7 — RAG vectorstore
# ─────────────────────────────────────────────────────────────────────────────

def run_rag_build(df: pd.DataFrame):
    logger.info("=" * 60)
    logger.info("STEP 7 — RAG Vectorstore Build")
    logger.info("=" * 60)
    from extractors.case_chunker       import CaseChunker
    from vectorstore.similarity_search import SimilaritySearch

    chunker = CaseChunker()
    records = df.to_dict("records")
    chunks  = chunker.chunk_batch(records[:2000])   # limit for speed

    texts    = [c["text"] for c in chunks]
    ids      = [c["chunk_id"] for c in chunks]
    metadata = [c["metadata"] for c in chunks]

    ss = SimilaritySearch()
    ss.build(texts, ids, metadata)
    logger.info("Vectorstore built with %d chunks.", len(chunks))


# ─────────────────────────────────────────────────────────────────────────────
# STEP 8 — Final summary
# ─────────────────────────────────────────────────────────────────────────────

def print_final_summary(best_models: dict):
    logger.info("=" * 60)
    logger.info("PIPELINE COMPLETE")
    logger.info("=" * 60)
    from evaluation.reporter import EvaluationReporter
    EvaluationReporter().print_summary()

    print("\n📁 Output saved to:", OUTPUT_DIR)
    print("   ├── clean_data.csv")
    print("   ├── unknown_case_data.csv")
    print("   ├── full_data.csv")
    print("   ├── reports/  (JSON + CSV per target)")
    print("   ├── plots/    (EDA + confusion matrices + SHAP + time series)")
    print("   ├── models/   (best model .joblib files)")
    print("   └── vectorstore/")

    print("\n🏆 Best Models:")
    for target, (name, _) in best_models.items():
        print(f"   {target:<30}  →  {name}")


# ─────────────────────────────────────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────────────────────────────────────

def main():
    args = parse_args()

    # ── Step 1: ETL ──────────────────────────────────────────────────
    if args.skip_etl:
        clean_df = load_clean_data()
    else:
        clean_df, unknown_df = run_etl(force=args.force_etl)
        logger.info("Clean rows: %d | Unknown rows: %d",
                    len(clean_df), len(unknown_df))

    if args.etl_only:
        logger.info("--etl-only flag set. Exiting after ETL.")
        return

    # ── Step 2: EDA ──────────────────────────────────────────────────
    run_eda(clean_df)

    # ── Step 3: Encoding ─────────────────────────────────────────────
    enc, matrices, y, dfs = run_encoding(clean_df)

    # ── Step 4: Modeling ─────────────────────────────────────────────
    best_models = run_modeling(clean_df, enc, matrices, y, dfs)

    # ── Step 5: Explainability ───────────────────────────────────────
    run_explainability(best_models, enc, clean_df, skip_shap=args.no_shap, matrices=matrices)

    # ── Step 6: Time Series ──────────────────────────────────────────
    run_time_series(clean_df)

    # ── Step 7: RAG (optional) ───────────────────────────────────────
    if not args.no_rag:
        try:
            run_rag_build(clean_df)
        except Exception as e:
            logger.warning("RAG build skipped: %s", e)

    # ── Step 8: Summary ──────────────────────────────────────────────
    print_final_summary(best_models)


if __name__ == "__main__":
    main()
