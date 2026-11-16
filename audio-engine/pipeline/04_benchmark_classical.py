"""
ÉTAPE 6 (v2) : ENTRAÎNEMENT SUR LES CYCLES + K-FOLD + VOTE PAR ENREGISTREMENT, tout dans MLflow.

Règle d'or : le k-fold se fait sur les ENREGISTREMENTS (stratifié par label, groupé par group_id).
Tous les cycles d'un enregistrement vont dans le MÊME pli.

Nouveautés v2 :
  - plusieurs graines (--n-seeds) : chaque métrique clé est donnée en moyenne +- écart-type.
    Avec peu d'enregistrements, un seul k-fold est trop bruité pour comparer deux modèles.
  - plusieurs jeux de features de cycles comparés dans le même lancement :
      mfcc    : durée, pics secondaires, enveloppe, MFCC (colonnes sans "band")
      aligned : profil énergie x bandes de fréquence x tranches de temps du cycle (colonnes "band*")
      all     : les deux
  - --exclude-sources : retire des sources (entraînement ET évaluation), ex. letter_e
                    
Runs MLflow (mêmes enregistrements, mêmes plis) :
  rec_mfcc26_xgb          : ancienne approche, 26 MFCC par enregistrement (référence)
  seg_stats_only_rf       : source + stats de segmentation seulement (plancher)
  cycles_xgb_vote_<set>   : XGBoost sur les cycles, moyenne des probabilités par enregistrement

Chaque cycle est pondéré par 1 / (nb de cycles de son enregistrement).

Lancer :
  python pipeline/04_benchmark_classical.py --exclude-sources letter_e --experiment pcg-cycles-cv-sans-e
"""
import argparse
import os

import mlflow
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import precision_recall_fscore_support, roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

META_COLS = ["path", "label", "source", "group_id", "cycle_idx", "rec_i"]
KEY_METRICS = ["auc_global", "auc_macro_sources", "sens_at_spec90", "spec_at_sens90",
               "f1_at_best_thr"]


def make_xgb(y_train, n_estimators=300):
    ratio = float((y_train == 0).sum() / max(1, (y_train == 1).sum()))
    return XGBClassifier(n_estimators=n_estimators, max_depth=4, learning_rate=0.05,
                         subsample=0.8, colsample_bytree=0.8, scale_pos_weight=ratio,
                         eval_metric="logloss", random_state=42, n_jobs=-1)


def make_rf(y_train):
    return RandomForestClassifier(n_estimators=300, class_weight="balanced", n_jobs=-1,
                                  random_state=42)


def make_dt(y_train):
    return DecisionTreeClassifier(max_depth=6, min_samples_leaf=15, class_weight="balanced",
                                  random_state=42)


def make_svm(y_train):
    return make_pipeline(StandardScaler(),
                         SVC(kernel="rbf", C=1.0, class_weight="balanced", probability=True,
                             random_state=42))


def make_fold(X, y, groups, n_splits, seed):
    skf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    fold = np.full(len(y), -1)
    for k, (_, te) in enumerate(skf.split(X, y, groups)):
        fold[te] = k
    return fold


def rec_cv(X, y, fold, make_model):
    """k-fold classique, une ligne = un enregistrement."""
    oof = np.zeros(len(y))
    for k in np.unique(fold):
        te = fold == k
        m = make_model(y[~te])
        m.fit(X[~te], y[~te])
        oof[te] = m.predict_proba(X[te])[:, 1]
    return oof


def cycles_cv(cyc, feature_cols, rec_y, fold, make_model):
    """Entraîne sur les cycles, prédit les cycles du pli de test, moyenne par enregistrement."""
    Xc = cyc[feature_cols].values
    rec_i = cyc.rec_i.values
    yc = rec_y[rec_i]
    fc = fold[rec_i]
    w = 1.0 / cyc.groupby("rec_i")["rec_i"].transform("size").values
    proba = np.zeros(len(cyc))
    for k in np.unique(fold):
        te = fc == k
        m = make_model(rec_y[fold != k])
        m.fit(Xc[~te], yc[~te], sample_weight=w[~te])
        proba[te] = m.predict_proba(Xc[te])[:, 1]
    rec_proba = pd.Series(proba).groupby(rec_i).mean()
    oof = np.zeros(len(rec_y))
    oof[rec_proba.index.values] = rec_proba.values
    return oof, float(roc_auc_score(yc, proba))


def evaluate(src, y, p):
    out = {"auc_global": float(roc_auc_score(y, p))}
    per = []
    for s in np.unique(src):
        idx = src == s
        if idx.sum() >= 30 and len(np.unique(y[idx])) == 2:
            a = float(roc_auc_score(y[idx], p[idx]))
            out[f"auc_{s}"] = a
            per.append(a)
    out["auc_macro_sources"] = float(np.mean(per))
    fpr, tpr, _ = roc_curve(y, p)
    out["sens_at_spec90"] = float(tpr[fpr <= 0.10].max())      # anormaux détectés pour 10 % de fausses alertes
    out["spec_at_sens90"] = float(1 - fpr[tpr >= 0.90].min())   # normaux écartés quand on détecte 90 % des anormaux
    pr, rc, f1, _ = precision_recall_fscore_support(
        y, (p >= 0.5).astype(int), average="binary", pos_label=1, zero_division=0)
    out.update({"precision_thr50": float(pr), "recall_thr50": float(rc), "f1_thr50": float(f1)})
    best_t, best_f1 = 0.5, -1.0
    for t in np.arange(0.05, 0.96, 0.01):
        _, _, f, _ = precision_recall_fscore_support(
            y, (p >= t).astype(int), average="binary", pos_label=1, zero_division=0)
        if f > best_f1:
            best_t, best_f1 = float(t), float(f)
    out.update({"best_threshold": best_t, "f1_at_best_thr": best_f1})
    return out


def main(a):
    seg = pd.read_csv(a.seg_csv)
    cyc = pd.read_csv(a.cycles_csv)
    mining = pd.read_csv(a.mining_csv)
    mining = mining[~mining.is_bad].reset_index(drop=True)
    X_base_all = np.load(a.features)
    assert len(X_base_all) == len(mining), (
        "features_baseline.npy ne correspond pas à data_mining_report.csv (supprime-le, relance l'étape 2)")

    # Enregistrements retenus = au moins un cycle, hors sources exclues
    rec = seg[seg.n_cycles >= 1].reset_index(drop=True)
    if a.exclude_sources:
        rec = rec[~rec.source.isin(a.exclude_sources)].reset_index(drop=True)
    pos_in_mining = {p: i for i, p in enumerate(mining.path)}
    rec_idx = rec.path.map(pos_in_mining)
    assert rec_idx.notna().all(), "des enregistrements de la segmentation sont absents du rapport"
    X_base = X_base_all[rec_idx.astype(int).values]

    y = rec.label.values
    groups = rec.group_id.values
    src = rec.source.values

    # Cycles rattachés à leur enregistrement (les cycles des sources exclues disparaissent ici)
    rec_pos = {p: i for i, p in enumerate(rec.path)}
    cyc["rec_i"] = cyc.path.map(rec_pos)
    cyc = cyc.dropna(subset=["rec_i"]).reset_index(drop=True)
    cyc["rec_i"] = cyc.rec_i.astype(int)

    all_cols = [c for c in cyc.columns if c not in META_COLS]
    band_cols = [c for c in all_cols if c.startswith("band")]
    base_cols = [c for c in all_cols if not c.startswith("band")]
    feature_sets = {"mfcc": base_cols}
    if band_cols:
        feature_sets["aligned"] = band_cols + ["duration_s", "n_subpeaks"]
        feature_sets["all"] = all_cols

    seg_cols = ["n_cycles", "n_dom_peaks", "n_rejected", "periodicity", "period_s",
                "coverage", "hr_bpm"]
    X_seg = np.column_stack([rec[seg_cols].values,
                             pd.get_dummies(rec.source).astype(float).values])

    # Features agrégées par enregistrement (moyenne et écart-type de ses cycles) pour DT et SVM :
    # un SVM avec probabilités est trop lent sur des dizaines de milliers de cycles.
    agg = cyc.groupby("rec_i")[all_cols].agg(["mean", "std"]).fillna(0)
    assert len(agg) == len(rec), "certains enregistrements n'ont aucun cycle"
    X_agg = agg.values

    seeds = [42 + i for i in range(a.n_seeds)]
    folds_by_seed = [make_fold(X_base, y, groups, a.n_splits, s) for s in seeds]

    # Fichier de plis UNIQUE : tous les modèles du benchmark (y compris le deep learning) le relisent
    splits = rec[["path", "label", "source", "group_id"]].copy()
    for s, f in zip(seeds, folds_by_seed):
        splits[f"fold_{s}"] = f
    splits.to_csv("splits.csv", index=False)

    runs = [("rec_mfcc26_xgb", lambda f: (rec_cv(X_base, y, f, make_xgb), None)),
            ("seg_stats_only_rf", lambda f: (rec_cv(X_seg, y, f, make_rf), None))]
    runs += [("rec_agg_dt", lambda f: (rec_cv(X_agg, y, f, make_dt), None)),
             ("rec_agg_svm", lambda f: (rec_cv(X_agg, y, f, make_svm), None))]
    for fs_name, cols in feature_sets.items():
        runs.append((f"cycles_xgb_vote_{fs_name}",
                     lambda f, cols=cols: cycles_cv(cyc, cols, y, f, make_xgb)))

    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000"))
    mlflow.set_experiment(a.experiment)

    oof_table = rec[["path", "label", "source", "group_id"]].copy()
    oof_table["fold_seed0"] = folds_by_seed[0]
    summary = []

    with mlflow.start_run(run_name="06_cycles_cv"):
        mlflow.log_params({
            "n_splits": a.n_splits, "n_seeds": a.n_seeds,
            "cv": "StratifiedGroupKFold sur enregistrements",
            "excluded_sources": ",".join(a.exclude_sources) or "none",
            "n_recordings_used": len(rec), "n_abnormal_used": int(y.sum()),
            "n_cycles": len(cyc), "feature_sets": ",".join(feature_sets),
            "cycle_weight": "1/nb_cycles_enregistrement", "aggregation": "moyenne_des_probabilites"})

        for name, fn in runs:
            with mlflow.start_run(run_name=name, nested=True):
                per_seed = []
                for si, f in enumerate(folds_by_seed):
                    oof, cycle_auc = fn(f)
                    res = evaluate(src, y, oof)
                    per_seed.append(res)
                    if si == 0:
                        oof0, res0 = oof, dict(res)
                        if cycle_auc is not None:
                            res0["auc_cycle_level"] = cycle_auc
                agg = {}
                for k in KEY_METRICS:
                    vals = [r[k] for r in per_seed]
                    agg[f"{k}_mean"] = float(np.mean(vals))
                    agg[f"{k}_std"] = float(np.std(vals))
                mlflow.log_param("config", name)
                mlflow.log_metrics(res0)     # détail par source : graine 42
                mlflow.log_metrics(agg)      # moyenne +- écart-type sur les graines
                oof_table[f"proba_{name}"] = oof0
                summary.append({"config": name, **{k: round(v, 4) for k, v in agg.items()}})
                print(name, {k: round(v, 3) for k, v in agg.items()})

        oof_table.to_csv("oof_predictions.csv", index=False)
        sm = pd.DataFrame(summary)
        sm.to_csv("summary_cycles.csv", index=False)
        mlflow.log_artifact("oof_predictions.csv")
        mlflow.log_artifact("splits.csv")
        mlflow.log_artifact("summary_cycles.csv")
        print(sm[["config", "auc_global_mean", "auc_macro_sources_mean", "auc_macro_sources_std",
                  "sens_at_spec90_mean", "f1_at_best_thr_mean"]].to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cycles-csv", default="cycles_features.csv")
    ap.add_argument("--seg-csv", default="segmentation_recordings.csv")
    ap.add_argument("--mining-csv", default="data_mining_report.csv")
    ap.add_argument("--features", default="features_baseline.npy")
    ap.add_argument("--experiment", default="pcg-cycles-cv")
    ap.add_argument("--n-splits", type=int, default=5)
    ap.add_argument("--n-seeds", type=int, default=3, help="nombre de k-folds répétés")
    ap.add_argument("--exclude-sources", nargs="*", default=[],
                    help="sources à exclure (entraînement ET évaluation), ex. letter_e")
    main(ap.parse_args())