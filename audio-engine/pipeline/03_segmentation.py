"""
ÉTAPE 5 (v2) : SEGMENTATION PAR PIC CARDIAQUE DOMINANT, tout documenté dans MLflow.

Pourquoi une v2 : la v1 cherchait S1 puis S2 puis S1. Sur un enregistrement avec un souffle,
l'énergie du souffle crée des pics supplémentaires et la règle échoue (cycles manqués).
La v2 s'appuie sur le RYTHME : un seul pic dominant par battement.

Pour chaque enregistrement :
  1. charge, rééchantillonne à 2000 Hz, normalise
  2. filtre 25-400 Hz (pour DÉTECTER seulement) + enveloppe d'énergie de Shannon
  3. estime la période cardiaque T (autocorrélation de l'enveloppe)
  4. garde UN pic dominant par période : le plus grand dans une fenêtre de 0,7 x T
  5. cycle = intervalle entre deux pics dominants consécutifs, gardé si sa durée est proche de T
     (un battement sauté donne un cycle ~2 x T : il est rejeté)
  6. features par cycle, calculées sur le signal NON filtré : durée, amplitude, nombre de pics
     secondaires (indice de souffle), énergie, MFCC moyenne/écart-type

Sorties MLflow : taux de segmentation (global, par source, par classe), couverture, rythme,
figures de CONTRÔLE VISUEL, segmentation_recordings.csv, cycles_features.csv (avec group_id).

Essai rapide :
  python pipeline/03_segmentation.py --max-files 200
Tout le dataset :
  python pipeline/03_segmentation.py
"""
import argparse
import os
from pathlib import Path
import sys

import matplotlib
import mlflow
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.segmentation import (  # noqa: E402
    ESR,
    IMG_F,
    IMG_T,
    MAX_CYCLE_S,
    MIN_CYCLE_S,
    SR,
    process_file,
)


def plot_example(res, title):
    y, env = res["y"], res["env"]
    t, te = np.arange(len(y)) / SR, np.arange(len(env)) / ESR
    fig, ax = plt.subplots(2, 1, figsize=(12, 5), sharex=True)
    ax[0].plot(t, y, lw=0.5)
    ax[0].set_title(f"{title}   [{res['status']}]")
    for k, (p0, p1) in enumerate(res["cycles"]):
        ax[0].axvspan(p0 / ESR, p1 / ESR, alpha=0.12 if k % 2 == 0 else 0.04, color="tab:blue")
    ax[1].plot(te, env, lw=0.8)
    if len(res["sub"]):
        ax[1].plot(res["sub"] / ESR, env[res["sub"]], ".", color="gray")
    if len(res["dom"]):
        ax[1].plot(res["dom"] / ESR, env[res["dom"]], "o", color="green")
    ax[1].set_xlabel("temps (s)  |  vert = pic dominant (borne de cycle), gris = pics secondaires")
    ax[1].set_xlim(0, min(10.0, te[-1]))
    return fig


def main(a):
    df = pd.read_csv(a.mining_csv)
    df = df[~df.is_bad].reset_index(drop=True)
    if a.exclude_sources:
        df = df[~df.source.isin(a.exclude_sources)].reset_index(drop=True)
    if a.max_files:
        df = df.sample(a.max_files, random_state=42).reset_index(drop=True)

    rng = np.random.RandomState(42)
    plot_idx = set()
    for _, g in df.groupby("source"):
        plot_idx |= set(rng.choice(g.index.values, size=min(a.n_plots, len(g)), replace=False))

    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000"))
    mlflow.set_experiment(a.experiment)

    rec_rows, cyc_rows, images = [], [], []
    with mlflow.start_run(run_name="05_segmentation_v2"):
        mlflow.log_params({"method": "pic_dominant_par_periode", "sr": SR,
                           "bandpass_detection": "25-400Hz", "envelope": "shannon",
                           "envelope_sr": ESR, "prominence": a.prominence,
                           "min_periodicity": a.min_periodicity,
                           "min_cycle_s": MIN_CYCLE_S, "max_cycle_s": MAX_CYCLE_S,
                           "features_from": "signal_non_filtre", "n_files": len(df)})
        for i, row in enumerate(df.itertuples(index=False)):
            res = process_file(row, a)
            base = {"path": row.path, "label": row.label, "source": row.source,
                    "group_id": row.group_id}
            if res is None:
                rec_rows.append({**base, "n_cycles": 0, "status": "too_short"})
                continue
            n_c = len(res["cycles"])
            durs = [f["duration_s"] for f in res["feats"]]
            rec_rows.append({
                **base, "n_cycles": n_c, "n_dom_peaks": int(len(res["dom"])),
                "n_rejected": max(0, int(len(res["dom"])) - 1 - n_c),
                "periodicity": res["conf"],
                "period_s": res["T"] if res["T"] else np.nan,
                "coverage": float(sum(durs) / (len(res["y"]) / SR)),
                "hr_bpm": 60.0 / float(np.median(durs)) if durs else np.nan,
                "status": res["status"]})
            for k, f in enumerate(res["feats"]):
                cyc_rows.append({**base, "cycle_idx": k, **f})
                if a.save_images:
                    images.append(res["imgs"][k])
            if i in plot_idx:
                name = f"{row.source}_{'abn' if row.label == 1 else 'nor'}_{Path(row.path).stem}"
                fig = plot_example(res, name)
                mlflow.log_figure(fig, f"seg_examples/{name}.png")
                plt.close(fig)
            if i % 200 == 0:
                print(f"{i}/{len(df)}")

        rec = pd.DataFrame(rec_rows)
        cyc = pd.DataFrame(cyc_rows)
        ok = rec.n_cycles >= 1
        mlflow.log_metrics({
            "n_recordings": len(rec),
            "pct_recordings_with_cycles": float(ok.mean()),
            "n_cycles_total": int(rec.n_cycles.sum()),
            "n_rejected_cycles_total": int(rec["n_rejected"].fillna(0).sum()),
            "cycles_per_recording_median": float(rec.n_cycles[ok].median()) if ok.any() else 0.0,
            "hr_bpm_median": float(np.nan_to_num(rec.hr_bpm.median())),
            "periodicity_median": float(np.nan_to_num(rec["periodicity"].median())),
            "coverage_median": float(rec["coverage"][ok].median()) if ok.any() else 0.0,
            "pct_coverage_ge_50": float((rec["coverage"] >= 0.5).mean()),
        })
        for s, g in rec.groupby("source"):
            mlflow.log_metric(f"pct_with_cycles_{s}", float((g.n_cycles >= 1).mean()))
            mlflow.log_metric(f"coverage_median_{s}", float(np.nan_to_num(g["coverage"].median())))
        # biais éventuel : la segmentation marche-t-elle aussi bien sur les anormaux ?
        for lab, name in ((0, "normal"), (1, "abnormal")):
            g = rec[rec.label == lab]
            gk = g[g.n_cycles >= 1]
            mlflow.log_metrics({
                f"pct_with_cycles_{name}": float((g.n_cycles >= 1).mean()),
                f"coverage_median_{name}": float(np.nan_to_num(g["coverage"].median())),
                f"cycles_per_rec_median_{name}": float(gk.n_cycles.median()) if len(gk) else 0.0,
                f"hr_bpm_median_{name}": float(np.nan_to_num(gk.hr_bpm.median())),
            })

        fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
        ax[0].hist(rec.hr_bpm.dropna(), bins=40)
        ax[0].set_title("Rythme cardiaque estimé (bpm)")
        ax[1].hist(rec["coverage"].dropna().clip(0, 1.2), bins=40)
        ax[1].set_title("Couverture (part de l'enregistrement en cycles valides)")
        mlflow.log_figure(fig, "plots/segmentation_overview.png")
        plt.close(fig)

        if a.save_images and images:
            arr = np.stack(images)                       # (N, 64, 64) uint8
            np.save("cycle_images.npy", arr)             # ligne i  <->  ligne i de cycle_images_index.csv
            # Index écrit dans la MÊME exécution que les images : jamais désaligné, même si
            # cycles_features.csv est écrasé plus tard par un autre lancement.
            cyc[["path", "label", "source", "group_id", "cycle_idx"]].to_csv(
                "cycle_images_index.csv", index=False)
            mlflow.log_params({"images_shape": str(arr.shape), "images_file": "cycle_images.npy"})

            def mean_img(mask):
                return arr[mask].mean(axis=0) / 255.0 if mask.any() else np.zeros((IMG_F, IMG_T))

            srcs = sorted(cyc.source.unique())
            fig, ax = plt.subplots(len(srcs), 3, figsize=(8, 2.3 * len(srcs)), squeeze=False)
            for i, s in enumerate(srcs):
                in_s = (cyc.source == s).values
                m0 = mean_img(in_s & (cyc.label == 0).values)
                m1 = mean_img(in_s & (cyc.label == 1).values)
                ax[i, 0].imshow(m0, origin="lower", aspect="auto", vmin=0, vmax=1)
                ax[i, 1].imshow(m1, origin="lower", aspect="auto", vmin=0, vmax=1)
                ax[i, 2].imshow(m1 - m0, origin="lower", aspect="auto", cmap="coolwarm",
                                vmin=-0.3, vmax=0.3)
                ax[i, 0].set_ylabel(s, fontsize=8)
                for j, t in enumerate(("normal (moyenne)", "anormal (moyenne)", "anormal - normal")):
                    ax[i, j].set_title(t if i == 0 else "", fontsize=8)
                    ax[i, j].set_xticks([])
                    ax[i, j].set_yticks([])
            mlflow.log_figure(fig, "plots/mean_cycle_images.png")
            plt.close(fig)

            pick = np.random.RandomState(0).choice(len(arr), size=min(12, len(arr)), replace=False)
            fig, ax = plt.subplots(3, 4, figsize=(9, 6.5))
            for a_, k in zip(ax.ravel(), pick):
                a_.imshow(arr[k], origin="lower", aspect="auto")
                a_.set_title(f"{cyc.source.iloc[k]} | {'abn' if cyc.label.iloc[k] == 1 else 'nor'}",
                             fontsize=8)
                a_.set_xticks([])
                a_.set_yticks([])
            mlflow.log_figure(fig, "plots/sample_cycle_images.png")
            plt.close(fig)

        rec.to_csv("segmentation_recordings.csv", index=False)
        cyc.to_csv("cycles_features.csv", index=False)
        mlflow.log_artifact("segmentation_recordings.csv")
        mlflow.log_artifact("cycles_features.csv")
        print(rec.status.value_counts())
        print("cycles :", len(cyc), "| enregistrements segmentés :", round(float(ok.mean()), 3))
        print("couverture médiane :", round(float(rec["coverage"][ok].median()), 3),
              "| rythme médian (bpm) :", round(float(rec.hr_bpm.median()), 1))
        print(pd.crosstab(rec.status, rec.label))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mining-csv", default="data_mining_report.csv")
    ap.add_argument("--experiment", default="pcg-segmentation")
    ap.add_argument("--prominence", type=float, default=1.0,
                    help="sensibilité des pics dominants (plus grand = plus strict)")
    ap.add_argument("--min-periodicity", type=float, default=0.1,
                    help="seuil de régularité du rythme ; en dessous : weak_periodicity")
    ap.add_argument("--max-files", type=int, default=None, help="test rapide sur N fichiers")
    ap.add_argument("--n-plots", type=int, default=3, help="figures de contrôle par source")
    ap.add_argument("--save-images", action="store_true",
                    help="crée cycle_images.npy (une image 64x64 par cycle, pour le deep learning)")
    ap.add_argument("--exclude-sources", nargs="*", default=[],
                    help="sources ignorées dès la segmentation, ex. letter_e")
    main(ap.parse_args())