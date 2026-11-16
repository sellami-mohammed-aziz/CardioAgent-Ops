"""
ÉTAPE 9 (v2) : ENTRAÎNEMENT FINAL + PAQUET DE MODÈLES (bundle) pour le service, tout dans MLflow.

Entraîne sur TOUS les enregistrements retenus (sans les sources exclues) :
  xgb_cycles_all  : XGBoost sur les cycles (features 'all'), poids 1/nb_cycles, moyenne par enregistrement
  svm_agg         : SVM sur les features agrégées (moyenne + écart-type des cycles) par enregistrement
  resnet18        : ResNet18 sur les images de cycles, moyenne par enregistrement  (--skip-resnet pour l'omettre)
  mfcc26_fallback : XGBoost sur 26 MFCC par enregistrement, pour les enregistrements NON segmentables

Nouveauté v2 — CASCADE EN SÉRIE au lieu d'une moyenne de percentiles :
  pour chaque enregistrement, le premier modèle dont le percentile s'écarte de 0,5
  d'au moins --cascade-margin tranche ; sinon on consulte le modèle suivant ;
  si aucun n'est sûr de lui, on prend la moyenne des percentiles consultés.
  "Échoué" = INCERTAIN (score proche de 0,5), pas "tort" : en production le vrai
  label n'existe pas, un modèle ne peut pas savoir qu'il s'est trompé.

À partir des prédictions hors-pli (OOF) des étapes 6 et 7, il calcule aussi :
  - les distributions de scores de référence (reference_scores.json)
  - le score de la cascade et ses points de fonctionnement (seuils) :
    sensibilité >= 0,80 / 0,85 / 0,90 et Youden

Sortie : final_bundle/ (modèles, bundle_meta.json, reference_scores.json), loggé dans MLflow.

Lancer :
  python pipeline/07_train_final.py --exclude-sources letter_e --seg-script pipeline/03_segmentation.py --dl-script pipeline/05_benchmark_dl.py
Sans deep learning (test rapide) :
  python pipeline/07_train_final.py --exclude-sources letter_e --skip-resnet
"""
import argparse
import copy
import importlib.util
import json
import os
from pathlib import Path

import joblib
import mlflow
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier

META_COLS = ["path", "label", "source", "group_id", "cycle_idx", "rec_i"]


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def make_xgb(y):
    ratio = float((y == 0).sum() / max(1, (y == 1).sum()))
    return XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.8,
                         colsample_bytree=0.8, scale_pos_weight=ratio, eval_metric="logloss",
                         random_state=42, n_jobs=-1)


def make_svm():
    return make_pipeline(StandardScaler(),
                         SVC(kernel="rbf", C=1.0, class_weight="balanced", probability=True,
                             random_state=42))


def aggregate_cycles(df, cols):
    """Moyenne et écart-type des cycles par enregistrement, colonnes entrelacées (moy, écart-type, moy, ...).
    CETTE fonction doit aussi servir à l'inférence."""
    g = df.groupby("rec_i")[cols]
    mean, std = g.mean(), g.std().fillna(0)
    out = np.empty((len(mean), 2 * len(cols)))
    out[:, 0::2] = mean.values
    out[:, 1::2] = std.values
    return mean.index.values, out


def percentile(ref_sorted, x):
    ref_sorted, x = np.asarray(ref_sorted), np.asarray(x)
    return (np.searchsorted(ref_sorted, x, "left") + np.searchsorted(ref_sorted, x, "right")) / (
        2.0 * len(ref_sorted))


def cascade_eval(member_scores, order, margin):
    """Cascade en série : le premier modèle dont le percentile s'écarte de 0,5
    d'au moins `margin` tranche. Si aucun n'est sûr de lui, moyenne des consultés.

    member_scores : dict {nom: np.array de percentiles, NaN = modèle indisponible pour cet enregistrement}
    Retourne : score final, indice du décideur (-1 = moyenne des consultés), nb de modèles consultés."""
    n = len(next(iter(member_scores.values())))
    final = np.full(n, np.nan)
    decider = np.full(n, -1)
    consulted = np.zeros(n, dtype=int)
    accum = np.zeros(n)
    for i, name in enumerate(order):
        s = member_scores[name]
        fire = (decider < 0) & np.isfinite(s) & (np.abs(s - 0.5) >= margin)
        final[fire] = s[fire]
        decider[fire] = i
        accum += np.where(np.isfinite(s), s, 0.0)
        consulted += np.isfinite(s).astype(int)
    rest = decider < 0
    final[rest] = accum[rest] / np.maximum(consulted[rest], 1)
    return final, decider, consulted


def operating_points(y, score):
    fpr, tpr, thr = roc_curve(y, score)
    pts = []
    for target in (0.80, 0.85, 0.90):
        i = int(np.argmax(tpr >= target))
        pts.append({"name": f"sens>={target:.2f}", "threshold": float(thr[i]),
                    "sensitivity": float(tpr[i]), "specificity": float(1 - fpr[i])})
    j = int(np.argmax(tpr - fpr))
    pts.append({"name": "youden", "threshold": float(thr[j]), "sensitivity": float(tpr[j]),
                "specificity": float(1 - fpr[j])})
    return pts


def train_resnet_final(a, dl, rec, imgs, idx, out_dir):
    """Entraîne ResNet18 sur tous les enregistrements ; 10 % (par groupes) servent à l'arrêt anticipé."""
    import torch
    import torch.nn as nn

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rec_y = rec.label.values.astype(int)
    grp = rec.group_id.values
    rec_i = idx.rec_i.values
    cycles_of = pd.Series(np.arange(len(rec_i))).groupby(rec_i).indices
    rng = np.random.RandomState(a.seed)
    torch.manual_seed(a.seed)

    all_rec = np.arange(len(rec))
    tr_i, va_i = next(GroupShuffleSplit(n_splits=1, test_size=a.val_frac, random_state=a.seed)
                      .split(all_rec, rec_y, grp))
    tr_set, va_set = all_rec[tr_i], all_rec[va_i]
    ratio = float((rec_y[tr_set] == 0).sum() / max(1, (rec_y[tr_set] == 1).sum()))
    sample = np.concatenate([cycles_of[r] for r in tr_set])
    s = imgs[rng.choice(sample, min(3000, len(sample)), replace=False)] / 255.0
    mean, std = float(s.mean()), float(s.std() + 1e-6)

    ns = argparse.Namespace(no_pretrained=a.no_pretrained, resnet_size=a.resnet_size)
    model = dl.build_model("resnet18", ns).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, a.epochs))
    crit = nn.CrossEntropyLoss(weight=torch.tensor([1.0, ratio], device=device))

    best, best_state, bad, hist = float("inf"), None, 0, []
    for epoch in range(a.epochs):
        model.train()
        ids = dl.sample_epoch(tr_set, cycles_of, a.max_cycles_per_rec, rng)
        rng.shuffle(ids)
        run, n = 0.0, 0
        for i in range(0, len(ids), a.batch_size):
            b = ids[i:i + a.batch_size]
            if len(b) < 2:
                continue
            xb = dl.to_tensor(imgs[b], mean, std, device)
            xb = torch.roll(xb, shifts=int(rng.randint(-3, 4)), dims=3)
            xb = xb + 0.05 * torch.randn_like(xb)
            yb = torch.from_numpy(rec_y[rec_i[b]]).long().to(device)
            opt.zero_grad()
            loss = crit(model(xb), yb)
            loss.backward()
            opt.step()
            run += loss.item() * len(b)
            n += len(b)
        sched.step()
        vids = dl.sample_epoch(va_set, cycles_of, a.max_cycles_per_rec, np.random.RandomState(123))
        vloss = dl.weighted_bce(dl.predict(model, imgs, vids, mean, std, device, a.batch_size),
                                rec_y[rec_i[vids]], ratio)
        hist.append((run / max(1, n), vloss))
        mlflow.log_metric("resnet_train_loss", run / max(1, n), step=epoch)
        mlflow.log_metric("resnet_val_loss", vloss, step=epoch)
        print(f"  [resnet18 final] époque {epoch + 1}/{a.epochs} train {run / max(1, n):.4f} val {vloss:.4f}")
        if vloss < best - 1e-4:
            best, best_state, bad = vloss, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= a.patience:
                break
    model.load_state_dict(best_state)
    torch.save(model.state_dict(), out_dir / "resnet18.pt")
    meta = {"img_mean": mean, "img_std": std, "resnet_size": a.resnet_size,
            "pretrained_loaded": bool(getattr(model, "pretrained_loaded", False)),
            "best_val_loss": best, "epochs_run": len(hist)}
    mlflow.log_metrics({"resnet_best_val_loss": best, "resnet_epochs_run": len(hist)})
    return meta


def main(a):
    out = Path(a.bundle_dir)
    out.mkdir(exist_ok=True)

    # ---------- données (même logique que l'étape 6)
    seg = pd.read_csv(a.seg_csv)
    cyc = pd.read_csv(a.cycles_csv)
    mining = pd.read_csv(a.mining_csv)
    mining = mining[~mining.is_bad].reset_index(drop=True)
    X_base_all = np.load(a.features)
    assert len(X_base_all) == len(mining), "features_baseline.npy ne correspond pas à data_mining_report.csv"

    rec = seg[seg.n_cycles >= 1]
    if a.exclude_sources:
        rec = rec[~rec.source.isin(a.exclude_sources)]
    rec = rec.reset_index(drop=True)
    rec_pos = {p: i for i, p in enumerate(rec.path)}
    cyc["rec_i"] = cyc.path.map(rec_pos)
    cyc = cyc.dropna(subset=["rec_i"]).reset_index(drop=True)
    cyc["rec_i"] = cyc.rec_i.astype(int)
    all_cols = [c for c in cyc.columns if c not in META_COLS]
    y = rec.label.values.astype(int)
    print(f"{len(rec)} enregistrements, {len(cyc)} cycles, {len(all_cols)} features par cycle")

    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000"))
    mlflow.set_experiment(a.experiment)
    with mlflow.start_run(run_name="09_final_bundle"):
        mlflow.log_params({"n_recordings": len(rec), "n_cycles": len(cyc), "n_abnormal": int(y.sum()),
                           "excluded_sources": ",".join(a.exclude_sources) or "none",
                           "skip_resnet": a.skip_resnet, "seed": a.seed,
                           "ensemble_mode": "cascade_serie",
                           "cascade_margin": a.cascade_margin,
                           "cascade_order": ",".join(a.cascade_order) or "ordre par défaut (members)"})

        # ---------- 1. XGBoost sur les cycles
        yc = y[cyc.rec_i.values]
        w = 1.0 / cyc.groupby("rec_i")["rec_i"].transform("size").values
        xgb = make_xgb(y)
        xgb.fit(cyc[all_cols].values, yc, sample_weight=w)
        xgb.save_model(str(out / "xgb_cycles_all.json"))

        # ---------- 2. SVM sur features agrégées
        idx_rec, X_agg = aggregate_cycles(cyc, all_cols)
        assert (idx_rec == np.arange(len(rec))).all(), "certains enregistrements n'ont aucun cycle"
        svm = make_svm().fit(X_agg, y)
        joblib.dump(svm, out / "svm_agg.joblib")

        # ---------- 3. Repli : 26 MFCC par enregistrement (tous les enregistrements non exclus)
        keep = ~mining.source.isin(a.exclude_sources).values
        yfb = mining.label.values[keep].astype(int)
        fb = make_xgb(yfb).fit(X_base_all[keep], yfb)
        fb.save_model(str(out / "mfcc26_fallback.json"))

        # ---------- 4. ResNet18 sur images
        members = {"xgb_cycles_all": "proba_cycles_xgb_vote_all", "svm_agg": "proba_rec_agg_svm"}
        resnet_meta = None
        if not a.skip_resnet:
            dl = load_module(a.dl_script, "dl_mod")
            imgs = np.load(a.images)
            idx = pd.read_csv(a.index)
            assert len(imgs) == len(idx), "cycle_images.npy et cycle_images_index.csv ne sont pas alignés"
            idx["rec_i"] = idx.path.map(rec_pos)
            ok = idx.rec_i.notna().values
            imgs, idx = imgs[ok], idx[ok].reset_index(drop=True)
            idx["rec_i"] = idx.rec_i.astype(int)
            resnet_meta = train_resnet_final(a, dl, rec, imgs, idx, out)
            members["resnet18"] = "proba_dl_resnet18"

        # ---------- 5. Scores de référence, CASCADE en série et seuils (à partir des OOF)
        oof = pd.read_csv(a.oof_classical)
        cols = ["path", "label"] + [c for c in members.values() if c in oof.columns]
        merged = oof[cols + ["proba_rec_mfcc26_xgb"]].copy()
        if "resnet18" in members:
            dlo = pd.read_csv(a.oof_dl)
            merged = merged.merge(dlo[["path", "proba_dl_resnet18"]], on="path", how="inner")
        merged = merged.dropna().reset_index(drop=True)
        ref = {name: np.sort(merged[col].values) for name, col in members.items()}
        ref["mfcc26_fallback"] = np.sort(merged["proba_rec_mfcc26_xgb"].values)

        # percentiles de chaque modèle = échelle commune (~U[0,1] par construction)
        member_scores = {name: percentile(ref[name], merged[col].values)
                         for name, col in members.items()}
        ym = merged.label.values.astype(int)

        # ordre de la cascade : premier consulté = tête de chaîne
        order = a.cascade_order if a.cascade_order else list(members)
        unknown = [n for n in order if n not in member_scores]
        assert not unknown, (f"modèles inconnus dans --cascade-order : {unknown} "
                             f"(disponibles : {list(member_scores)})")
        cascade_score, decider, consulted = cascade_eval(member_scores, order, a.cascade_margin)

        ens_auc = float(roc_auc_score(ym, cascade_score))
        points = operating_points(ym, cascade_score)
        fb_points = operating_points(ym, percentile(ref["mfcc26_fallback"],
                                                    merged["proba_rec_mfcc26_xgb"].values))
        print(f"cascade ({' -> '.join(order)}, marge {a.cascade_margin}) : "
              f"AUC hors-pli = {ens_auc:.4f} sur {len(merged)} enregistrements")
        for p in points:
            print(f"  {p['name']:>10s}  seuil {p['threshold']:.3f}  sens {p['sensitivity']:.3f}  spéc {p['specificity']:.3f}")

        mlflow.log_metric("cascade_oof_auc_global", ens_auc)
        mlflow.log_metric("cascade_margin", a.cascade_margin)
        mlflow.log_metric("cascade_avg_models_consulted", float(consulted.mean()))
        mlflow.log_metric("cascade_pct_no_confident_model", float((decider < 0).mean()))
        for i, name in enumerate(order):
            n_i = int((decider == i).sum())
            mlflow.log_metrics({f"cascade_decided_by_{name}": n_i,
                                f"cascade_pct_decided_by_{name}": n_i / len(ym)})
        for p in points:
            tag = p["name"].replace(">=", "_ge_").replace(".", "")
            mlflow.log_metrics({f"op_{tag}_threshold": p["threshold"], f"op_{tag}_sens": p["sensitivity"],
                                f"op_{tag}_spec": p["specificity"]})

        json.dump({k: [round(float(v), 6) for v in arr] for k, arr in ref.items()},
                  open(out / "reference_scores.json", "w"))
        meta = {
            "ensemble_members": list(members),
            "ensemble_mode": "cascade_serie",
            "cascade": {
                "order": order,
                "margin": a.cascade_margin,
                "rule": ("un modèle tranche si |percentile - 0,5| >= margin ; sinon on passe au "
                         "modèle suivant ; si aucun n'est sûr de lui, moyenne des percentiles consultés"),
                "score_final": "percentile du modèle décideur (ou moyenne des consultés)",
            },
            "operating_points": points, "fallback_operating_points": fb_points,
            "cascade_oof_auc_global": ens_auc,
            "cycle_feature_columns": all_cols,
            "aggregate_features": "colonnes entrelacées : moyenne, écart-type, par colonne (aggregate_cycles)",
            "cycle_weight": "1/nb_cycles", "recording_score": "moyenne des probabilités des cycles",
            "excluded_sources": a.exclude_sources, "n_recordings": len(rec), "n_cycles": len(cyc),
            "resnet": resnet_meta,
            "segmentation": {k: getattr(a, k) for k in ("prominence", "min_periodicity")},
            "note": "Les paramètres de segmentation (SR, bandes, tranches, taille d'image...) sont ceux "
                    "du script de segmentation utilisé : les reprendre à l'identique en inférence.",
        }
        json.dump(meta, open(out / "bundle_meta.json", "w"), indent=2, ensure_ascii=False)
        mlflow.log_artifacts(str(out), artifact_path="final_bundle")
        print("bundle écrit dans", out.resolve())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seg-csv", default="segmentation_recordings.csv")
    ap.add_argument("--cycles-csv", default="cycles_features.csv")
    ap.add_argument("--mining-csv", default="data_mining_report.csv")
    ap.add_argument("--features", default="features_baseline.npy")
    ap.add_argument("--images", default="cycle_images.npy")
    ap.add_argument("--index", default="cycle_images_index.csv")
    ap.add_argument("--oof-classical", default="oof_predictions.csv")
    ap.add_argument("--oof-dl", default="oof_dl_resnet18.csv")
    ap.add_argument("--dl-script", default=str(Path(__file__).with_name("05_benchmark_dl.py")))
    ap.add_argument("--bundle-dir", default="final_bundle")
    ap.add_argument("--experiment", default="pcg-final")
    ap.add_argument("--exclude-sources", nargs="*", default=[])
    ap.add_argument("--skip-resnet", action="store_true")
    ap.add_argument("--no-pretrained", action="store_true")
    ap.add_argument("--resnet-size", type=int, default=112)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--max-cycles-per-rec", type=int, default=8)
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--patience", type=int, default=4)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--prominence", type=float, default=1.0)
    ap.add_argument("--min-periodicity", type=float, default=0.1)
    ap.add_argument("--cascade-margin", type=float, default=0.2,
                    help="|percentile - 0,5| en dessous duquel un modèle est jugé incertain et on "
                         "passe au suivant (0,2 = les scores entre les 30e et 70e percentiles sont 'incertains')")
    ap.add_argument("--cascade-order", nargs="*", default=[],
                    help="ordre de consultation, ex. : xgb_cycles_all resnet18 svm_agg "
                         "(défaut : ordre de 'members')")
    main(ap.parse_args())