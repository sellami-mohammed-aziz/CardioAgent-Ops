"""
ÉTAPE 8 : COMPARAISON FINALE DES MODÈLES, avec incertitude, tout dans MLflow.

Réunit les prédictions hors-pli (OOF) de TOUS les modèles, évaluées sur les MÊMES enregistrements :
  oof_predictions.csv          (étape 6 : classiques, colonnes proba_<nom>, plis = fold_42)
  oof_dl_<modèle>.csv          (étape 7 : deep learning, colonne proba_dl_<modèle>, plis = fold_42)

Pourquoi un bootstrap : avec ~1 500 enregistrements, un écart de 0,02 d'AUC peut venir du hasard.
On rééchantillonne les GROUPES de patients (500 fois par défaut) et on recalcule tout sur le même
rééchantillon pour tous les modèles (comparaison appariée). Pour chaque modèle :
  - AUC moyen par source (métrique principale), AUC global, sensibilité à 90 % de spécificité,
    chacun avec un intervalle à 95 %
  - écart d'AUC moyen par source avec le modèle de référence, avec son intervalle :
    si l'intervalle ne contient pas 0, la différence est démontrée.

Lancer :
  python pipeline/06_compare_models.py --dl oof_dl_cnn.csv oof_dl_resnet18.csv oof_dl_transformer.csv
Option : --reference proba_rec_agg_svm   (modèle auquel on compare les autres)
"""
import argparse
import os

import matplotlib
import mlflow
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def metrics_for(y, src, p, sources):
    out = {"auc_global": float(roc_auc_score(y, p))}
    aucs = []
    for s in sources:
        m = src == s
        if m.sum() >= 30 and len(np.unique(y[m])) == 2:
            aucs.append(roc_auc_score(y[m], p[m]))
    out["auc_macro"] = float(np.mean(aucs)) if aucs else np.nan
    fpr, tpr, _ = roc_curve(y, p)
    out["sens_at_spec90"] = float(tpr[fpr <= 0.10].max())
    return out


def load_all(a):
    base = pd.read_csv(a.classical)
    keep = ["path", "label", "source", "group_id"]
    df = base[keep + [c for c in base.columns if c.startswith("proba_")]].copy()
    for f in a.dl:
        d = pd.read_csv(f)
        pc = [c for c in d.columns if c.startswith("proba_")]
        df = df.merge(d[["path"] + pc], on="path", how="inner")
    return df


def main(a):
    df = load_all(a)
    models = [c for c in df.columns if c.startswith("proba_")]
    n_before = len(df)
    df = df.dropna(subset=models).reset_index(drop=True)      # DL lancé sur certains plis seulement
    if a.ensemble:
        missing = [c for c in a.ensemble if c not in df.columns]
        assert not missing, f"colonnes inconnues : {missing} (colonnes disponibles : {models})"
        # moyenne des RANGS : les modèles n'ont pas la même calibration (SVM, XGBoost, réseaux)
        df["proba_ensemble"] = df[a.ensemble].rank(pct=True).mean(axis=1)
        models = [c for c in df.columns if c.startswith("proba_")]
        print("ensemble =", " + ".join(c.replace("proba_", "") for c in a.ensemble))
    print(f"{len(df)} enregistrements communs à {len(models)} modèles (sur {n_before})")
    ref = a.reference if a.reference in models else "proba_cycles_xgb_vote_all"
    if ref not in models:
        ref = models[0]
    y = df.label.values.astype(int)
    src = df.source.values
    sources = sorted(np.unique(src))
    P = df[models].values
    gids = df.group_id.unique()
    by_group = {g: idx for g, idx in df.groupby("group_id").indices.items()}

    point = {m: metrics_for(y, src, P[:, j], sources) for j, m in enumerate(models)}

    rng = np.random.RandomState(0)
    boots = {m: {"auc_global": [], "auc_macro": [], "sens_at_spec90": []} for m in models}
    for b in range(a.n_boot):
        idx = np.concatenate([by_group[g] for g in rng.choice(gids, len(gids))])
        yb, sb = y[idx], src[idx]
        if len(np.unique(yb)) < 2:
            continue
        for j, m in enumerate(models):
            r = metrics_for(yb, sb, P[idx, j], sources)
            for k, v in r.items():
                boots[m][k].append(v)
        if (b + 1) % 100 == 0:
            print(f"  bootstrap {b + 1}/{a.n_boot}")

    def ci(arr):
        arr = np.asarray(arr, dtype=float)
        return np.nanpercentile(arr, 2.5), np.nanpercentile(arr, 97.5)

    rows, pair_rows = [], []
    jref = models.index(ref)
    for j, m in enumerate(models):
        row = {"model": m.replace("proba_", "")}
        for k in ("auc_macro", "auc_global", "sens_at_spec90"):
            lo, hi = ci(boots[m][k])
            row[k] = round(point[m][k], 4)
            row[f"{k}_ic95"] = f"[{lo:.3f} ; {hi:.3f}]"
        rows.append(row)
        if m != ref:
            d = np.asarray(boots[m]["auc_macro"]) - np.asarray(boots[ref]["auc_macro"])
            lo, hi = ci(d)
            pair_rows.append({
                "model": m.replace("proba_", ""),
                "delta_auc_macro_vs_ref": round(point[m]["auc_macro"] - point[ref]["auc_macro"], 4),
                "ic95": f"[{lo:.3f} ; {hi:.3f}]",
                "verdict": ("différence démontrée" if (lo > 0 or hi < 0) else "non démontrée")})
    table = pd.DataFrame(rows).sort_values("auc_macro", ascending=False)
    pairs = pd.DataFrame(pair_rows).sort_values("delta_auc_macro_vs_ref", ascending=False)
    print("\n=== Modèles (AUC moyen par source, intervalle bootstrap à 95 %) ===")
    print(table[["model", "auc_macro", "auc_macro_ic95", "auc_global", "sens_at_spec90"]].to_string(index=False))
    print(f"\n=== Écart d'AUC moyen par source avec la référence : {ref.replace('proba_', '')} ===")
    print(pairs.to_string(index=False))

    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000"))
    mlflow.set_experiment(a.experiment)
    with mlflow.start_run(run_name="08_model_comparison"):
        mlflow.log_params({"n_recordings": len(df), "n_models": len(models), "n_boot": a.n_boot,
                           "bootstrap": "groupes de patients (group_id)", "reference": ref,
                           "classical_file": a.classical, "dl_files": ",".join(a.dl) or "none"})
        for m in models:
            name = m.replace("proba_", "")
            for k in ("auc_macro", "auc_global", "sens_at_spec90"):
                if not np.isnan(point[m][k]):
                    mlflow.log_metric(f"{k}.{name}", point[m][k])
        table.to_csv("model_comparison.csv", index=False)
        pairs.to_csv("pairwise_vs_reference.csv", index=False)
        mlflow.log_artifact("model_comparison.csv")
        mlflow.log_artifact("pairwise_vs_reference.csv")

        t = table.sort_values("auc_macro")
        lo = [ci(boots["proba_" + n]["auc_macro"])[0] for n in t.model]
        hi = [ci(boots["proba_" + n]["auc_macro"])[1] for n in t.model]
        fig, ax = plt.subplots(figsize=(7, 0.45 * len(t) + 1.5))
        ax.errorbar(t.auc_macro, range(len(t)),
                    xerr=[t.auc_macro - np.array(lo), np.array(hi) - t.auc_macro], fmt="o", capsize=3)
        ax.set_yticks(range(len(t)))
        ax.set_yticklabels(t.model, fontsize=8)
        ax.set_xlabel("AUC moyen par source (point = valeur, barre = intervalle bootstrap 95 %)")
        ax.grid(axis="x", alpha=0.3)
        fig.tight_layout()
        mlflow.log_figure(fig, "model_comparison.png")
        plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--classical", default="oof_predictions.csv")
    ap.add_argument("--dl", nargs="*", default=[], help="fichiers oof_dl_<modèle>.csv")
    ap.add_argument("--reference", default="proba_cycles_xgb_vote_all")
    ap.add_argument("--ensemble", nargs="*", default=[],
                    help="colonnes proba_* à moyenner (rangs) en un modèle 'ensemble', ex. "
                         "proba_cycles_xgb_vote_all proba_rec_agg_svm proba_dl_resnet18")
    ap.add_argument("--n-boot", type=int, default=500)
    ap.add_argument("--experiment", default="pcg-comparison")
    main(ap.parse_args())