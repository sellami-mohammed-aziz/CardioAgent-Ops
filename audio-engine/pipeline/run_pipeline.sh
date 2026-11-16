#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WORKDIR="${WORKDIR:-$ROOT/workdir}"
DATA_DIR="${DATA_DIR:-$ROOT/data/raw/train}"
EXCLUDE_SOURCES="${EXCLUDE_SOURCES:-letter_e}"
export MLFLOW_TRACKING_URI="${MLFLOW_TRACKING_URI:-http://localhost:5000}"

DATA_DIR="$(cd "$DATA_DIR" && pwd)"
mkdir -p "$WORKDIR"
cd "$WORKDIR"

echo "[1/7] data mining"
python "$ROOT/pipeline/01_data_mining.py" --data-dir "$DATA_DIR" --group-regex "^(\d+)_"
echo "[2/7] baseline features"
python "$ROOT/pipeline/02_baseline_features.py"
echo "[3/7] segmentation"
python "$ROOT/pipeline/03_segmentation.py" --exclude-sources "$EXCLUDE_SOURCES" --save-images
echo "[4/7] classical benchmark"
python "$ROOT/pipeline/04_benchmark_classical.py" --exclude-sources "$EXCLUDE_SOURCES"
echo "[5/7] deep learning benchmark"
python "$ROOT/pipeline/05_benchmark_dl.py" --models cnn resnet18 transformer
echo "[6/7] model comparison"
python "$ROOT/pipeline/06_compare_models.py" --dl oof_dl_cnn.csv oof_dl_resnet18.csv oof_dl_transformer.csv --ensemble proba_cycles_xgb_vote_all proba_rec_agg_svm proba_dl_resnet18
echo "[7/7] final training"
python "$ROOT/pipeline/07_train_final.py" --exclude-sources "$EXCLUDE_SOURCES"
