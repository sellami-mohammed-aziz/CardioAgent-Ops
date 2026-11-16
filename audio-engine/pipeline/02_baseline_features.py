"""
ÉTAPE 2 : FEATURES AMÉLIORÉES + VALIDATION CROISÉE SANS FUITE, tout dans MLflow.

On compare 3 "recettes" de données x 3 modèles = 9 runs MLflow (imbriqués) :
  - baseline : MFCC moyenne/écart-type (26 features), sans filtre
  - filtre   : idem + filtre passe-bande 25-400 Hz
  - enrichi  : filtre + deltas MFCC + spectral centroid/bandwidth/rolloff + ZCR + RMS

La validation croisée utilise group_id (créé à l'étape 1) : les fichiers
quasi-identiques ne sont jamais à la fois dans train et test.

Lancer :
  python pipeline/02_baseline_features.py --mining-csv data_mining_report.csv --experiment pcg-features-cv
"""
import argparse
from pathlib import Path
import os
import librosa
import matplotlib
import mlflow
import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, confusion_matrix, precision_recall_fscore_support,
                             roc_auc_score, roc_curve)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

try:
    from xgboost import XGBClassifier
except ImportError:
    XGBClassifier = None

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

TARGET_SR = 2000
N_FFT, HOP = 256, 128

RECIPES = {
    "baseline": dict(filt=False, enriched=False),
    "filtre": dict(filt=True, enriched=False),
    "enrichi": dict(filt=True, enriched=True),
}


# ---------------------------------------------------------------- features
def bandpass(y, lo=25, hi=400, order=4):
    sos = butter(order, [lo, hi], btype="band", fs=TARGET_SR, output="sos")
    return sosfiltfilt(sos, y)


def extract(path, filt, enriched):
    y, sr0 = librosa.load(path, sr=None)
    if sr0 != TARGET_SR:
        y = librosa.resample(y, orig_sr=sr0, target_sr=TARGET_SR)
    if filt:
        y = bandpass(y)
    y = y / (np.max(np.abs(y)) + 1e-9)

    mfcc = librosa.feature.mfcc(y=y, sr=TARGET_SR, n_mfcc=13, n_fft=N_FFT,
                                hop_length=HOP, n_mels=40)
    parts = [mfcc.mean(axis=1), mfcc.std(axis=1)]
    if enriched:
        delta = librosa.feature.delta(mfcc)
        parts += [delta.mean(axis=1), delta.std(axis=1)]
        S = np.abs(librosa.stft(y, n_fft=N_FFT, hop_length=HOP))
        extras = [
            librosa.feature.spectral_centroid(S=S, sr=TARGET_SR),
            librosa.feature.spectral_bandwidth(S=S, sr=TARGET_SR),
            librosa.feature.spectral_rolloff(S=S, sr=TARGET_SR),
            librosa.feature.zero_crossing_rate(y, frame_length=N_FFT, hop_length=HOP),
            librosa.feature.rms(S=S, frame_length=N_FFT),
        ]
        for f in extras:
            parts.append(np.array([f.mean(), f.std()]))
    return np.concatenate(parts)


def build_features(df, recipe_name, cfg):
    cache = Path(f"features_{recipe_name}.npy")
    if cache.exists():
        return np.load(cache)
    X = np.vstack([extract(p, **cfg) for p in df.path])
    np.save(cache, X)
    return X


# ----------------------------------------------------------------- modèles
def make_models(y):
    ratio = float((y == 0).sum() / max(1, (y == 1).sum()))
    models = {
        "random_forest": lambda: RandomForestClassifier(
            n_estimators=300, class_weight="balanced", n_jobs=-1, random_state=42),
        "svm_rbf": lambda: make_pipeline(
            StandardScaler(), SVC(kernel="rbf", class_weight="balanced",
                                  probability=True, random_state=42)),
    }
    if XGBClassifier is not None:
        models["xgboost"] = lambda: XGBClassifier(
            n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.8,
            colsample_bytree=0.8, scale_pos_weight=ratio, eval_metric="logloss",
            random_state=42)
    return models


# ------------------------------------------------------ validation croisée
def run_cv(X, y, groups, make_model, n_splits=5, seed=42):
    skf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    oof = np.zeros(len(y))
    folds = []
    for tr, te in skf.split(X, y, groups):
        m = make_model()
        m.fit(X[tr], y[tr])
        proba = m.predict_proba(X[te])[:, 1]
        oof[te] = proba
        pred = (proba >= 0.5).astype(int)
        p, r, f1, _ = precision_recall_fscore_support(
            y[te], pred, average="binary", pos_label=1, zero_division=0)
        folds.append(dict(accuracy=accuracy_score(y[te], pred), precision=p,
                          recall=r, f1=f1, auc=roc_auc_score(y[te], proba)))
    return oof, pd.DataFrame(folds)


def best_threshold(y, proba):
    best = (0.5, -1.0)
    for t in np.arange(0.05, 0.96, 0.01):
        _, _, f1, _ = precision_recall_fscore_support(
            y, (proba >= t).astype(int), average="binary", pos_label=1, zero_division=0)
        if f1 > best[1]:
            best = (float(t), float(f1))
    return best


def log_plots(y, oof, thr, run_label):
    fpr, tpr, _ = roc_curve(y, oof)
    fig, ax = plt.subplots()
    ax.plot(fpr, tpr)
    ax.plot([0, 1], [0, 1], "--", color="gray")
    ax.set_xlabel("Faux positifs")
    ax.set_ylabel("Rappel (vrais positifs)")
    ax.set_title(f"ROC {run_label}")
    mlflow.log_figure(fig, "roc_curve.png")
    plt.close(fig)

    cm = confusion_matrix(y, (oof >= thr).astype(int))
    fig, ax = plt.subplots()
    ax.imshow(cm, cmap="Blues")
    for (i, j), v in np.ndenumerate(cm):
        ax.text(j, i, int(v), ha="center", va="center")
    ax.set_xticks([0, 1], ["normal", "abnormal"])
    ax.set_yticks([0, 1], ["normal", "abnormal"])
    ax.set_xlabel("Prédit")
    ax.set_ylabel("Réel")
    ax.set_title(f"Matrice de confusion (seuil {thr:.2f})")
    mlflow.log_figure(fig, "confusion_matrix.png")
    plt.close(fig)


def main(args):
    df = pd.read_csv(args.mining_csv)
    n_before = len(df)
    df = df[~df.is_bad].reset_index(drop=True)
    y = df.label.values
    groups = df.group_id.values
    results = []
    MLFLOW_TRACKING_URI = os.getenv(
    "MLFLOW_TRACKING_URI",
    "http://localhost:5000"
)
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)

    mlflow.set_experiment(args.experiment)
    with mlflow.start_run(run_name="02 features cv mlflow"):
        mlflow.log_params({"mining_csv": args.mining_csv, "n_splits": args.n_splits,
                           "n_files_used": len(df), "n_files_removed_bad": n_before - len(df),
                           "n_groups": int(len(np.unique(groups))),
                           "cv": "StratifiedGroupKFold"})
        mlflow.log_artifact(args.mining_csv)

        # --- Test "raccourci" : prédire le label SANS l'audio (source, fréquence d'origine, durée...)
        # Si ce score est déjà élevé, le dataset contient des raccourcis : c'est le plancher à battre.
        meta = pd.get_dummies(df[["source"]]).astype(float)
        for c in ("orig_sr", "duration_s", "rms", "peak", "silence_ratio"):
            meta[c] = df[c].values
        with mlflow.start_run(run_name="shortcut_metadata_only", nested=True):
            oof_m, folds_m = run_cv(
                meta.values, y, groups,
                lambda: RandomForestClassifier(n_estimators=300, class_weight="balanced",
                                               n_jobs=-1, random_state=42),
                args.n_splits)
            for col in folds_m.columns:
                mlflow.log_metric(f"{col}_mean", float(folds_m[col].mean()))
            mlflow.log_metric("auc_oof", float(roc_auc_score(y, oof_m)))
            print("Raccourci (métadonnées seulement) :", folds_m.mean().round(3).to_dict())

        for recipe, cfg in RECIPES.items():
            X = build_features(df, recipe, cfg)
            for model_name, factory in make_models(y).items():
                with mlflow.start_run(run_name=f"{recipe}__{model_name}", nested=True):
                    mlflow.log_params({"recipe": recipe, **cfg, "model": model_name,
                                       "n_features": X.shape[1]})
                    oof, folds = run_cv(X, y, groups, factory, args.n_splits)
                    for col in folds.columns:
                        mlflow.log_metric(f"{col}_mean", float(folds[col].mean()))
                        mlflow.log_metric(f"{col}_std", float(folds[col].std()))
                    thr, f1_best = best_threshold(y, oof)
                    pred = (oof >= thr).astype(int)
                    _, rec_best, _, _ = precision_recall_fscore_support(
                        y, pred, average="binary", pos_label=1, zero_division=0)
                    mlflow.log_metrics({"best_threshold": thr, "f1_at_best_thr": f1_best,
                                        "recall_at_best_thr": float(rec_best),
                                        "auc_oof": float(roc_auc_score(y, oof))})
                    log_plots(y, oof, thr, f"{recipe}/{model_name}")
                    # métriques par source : le modèle marche-t-il partout, ou seulement sur une source ?
                    for s in df.source.unique():
                        idx = (df.source == s).values
                        if idx.sum() >= 30 and len(np.unique(y[idx])) == 2:
                            _, r_s, f_s, _ = precision_recall_fscore_support(
                                y[idx], (oof[idx] >= thr).astype(int),
                                average="binary", pos_label=1, zero_division=0)
                            mlflow.log_metrics({
                                f"auc_{s}": float(roc_auc_score(y[idx], oof[idx])),
                                f"recall_{s}": float(r_s),
                                f"f1_{s}": float(f_s),
                            })
                    results.append(dict(recipe=recipe, model=model_name,
                                        recall=folds.recall.mean(), f1=folds.f1.mean(),
                                        auc=folds.auc.mean(), f1_best_thr=f1_best,
                                        threshold=thr))
                    print(results[-1])

        summary = pd.DataFrame(results).sort_values("f1", ascending=False)
        summary.to_csv("summary_cv.csv", index=False)
        mlflow.log_artifact("summary_cv.csv")
        print(summary.to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mining-csv", default="data_mining_report.csv")
    ap.add_argument("--experiment", default="pcg-features-cv")
    ap.add_argument("--n-splits", type=int, default=5)
    main(ap.parse_args())