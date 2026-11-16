"""
ÉTAPE 1 : DATA MINING (audit du dataset), tout est documenté dans MLflow.

Ce script :
  1. parcourt data_dir/normal et data_dir/abnormal
  2. calcule des infos par fichier (durée, volume, silence, doublons...)
  3. cherche les doublons exacts et quasi-doublons (= probablement le même patient)
  4. crée un group_id (pseudo-patient) pour faire un split sans fuite de données
  5. envoie tout à MLflow : paramètres, métriques, graphiques, CSV

Lancer :
  python pipeline/01_data_mining.py --data-dir /chemin/dataset --experiment pcg-data-mining
Résultat important : data_mining_report.csv (réutilisé par l'étape 2).
"""
import argparse
import hashlib
import re
from pathlib import Path
import os
import librosa
import matplotlib
import mlflow
import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

TARGET_SR = 2000


def list_files(data_dir):
    rows = []
    for name, label in (("normal", 0), ("abnormal", 1)):
        for p in sorted((Path(data_dir) / name).rglob("*.wav")):
            rows.append((str(p), label))
    return rows


def describe_file(path):
    """Retourne les infos 'qualité' + un petit résumé MFCC (26 valeurs)."""
    md5 = hashlib.md5(Path(path).read_bytes()).hexdigest()
    y, sr0 = librosa.load(path, sr=None)
    if sr0 != TARGET_SR:
        y = librosa.resample(y, orig_sr=sr0, target_sr=TARGET_SR)
    peak = float(np.max(np.abs(y))) if len(y) else 0.0
    silence = float(np.mean(np.abs(y) < 0.01 * peak)) if peak > 0 else 1.0
    info = {
        "path": path,
        "md5": md5,
        "orig_sr": sr0,
        "duration_s": len(y) / TARGET_SR,
        "rms": float(np.sqrt(np.mean(y ** 2))) if len(y) else 0.0,
        "peak": peak,
        "silence_ratio": silence,
    }
    mfcc = librosa.feature.mfcc(y=y, sr=TARGET_SR, n_mfcc=13, n_fft=256,
                                hop_length=128, n_mels=40)
    emb = np.concatenate([mfcc.mean(axis=1), mfcc.std(axis=1)])
    for i, v in enumerate(emb):
        info[f"emb_{i}"] = float(v)
    return info


def save_fig(fig, name):
    mlflow.log_figure(fig, name)
    plt.close(fig)


def main(args):
    # Connexion au même serveur MLflow que les scripts d'entraînement
    MLFLOW_TRACKING_URI = os.getenv(
        "MLFLOW_TRACKING_URI",
        "http://localhost:5000"
    )
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)

    mlflow.set_experiment(args.experiment)
    with mlflow.start_run(
    run_name="01_DataMining_DatasetQuality_Deduplication"
):
        files = list_files(args.data_dir)
        mlflow.log_params({
            "data_dir": args.data_dir,
            "target_sr": TARGET_SR,
            "near_dup_threshold": args.near_dup_threshold,
            "min_duration_s": args.min_duration,
            "group_regex": args.group_regex or "none",
        })
        # empreinte du dataset : si les fichiers changent, ce tag change
        fingerprint = hashlib.md5("".join(p for p, _ in files).encode()).hexdigest()
        mlflow.set_tag("dataset_fingerprint", fingerprint)

        rows = []
        for i, (path, label) in enumerate(files):
            info = describe_file(path)
            info["label"] = label
            rows.append(info)
            if i % 200 == 0:
                print(f"{i}/{len(files)}")
        df = pd.DataFrame(rows)
        emb_cols = [c for c in df.columns if c.startswith("emb_")]

        # ---- 1. Équilibre des classes
        n_normal = int((df.label == 0).sum())
        n_abnormal = int((df.label == 1).sum())
        mlflow.log_metrics({
            "n_files": len(df),
            "n_normal": n_normal,
            "n_abnormal": n_abnormal,
            "imbalance_ratio": max(n_normal, n_abnormal) / max(1, min(n_normal, n_abnormal)),
        })
        fig, ax = plt.subplots()
        ax.bar(["normal", "abnormal"], [n_normal, n_abnormal])
        ax.set_title("Répartition des classes")
        save_fig(fig, "plots/class_balance.png")

        # ---- 2. Qualité des fichiers
        df["is_bad"] = (df.peak < 1e-6) | (df.duration_s < args.min_duration)
        mlflow.log_metrics({
            "n_bad_files": int(df.is_bad.sum()),
            "duration_mean_s": float(df.duration_s.mean()),
            "duration_median_s": float(df.duration_s.median()),
            "duration_max_s": float(df.duration_s.max()),
            "silence_ratio_mean": float(df.silence_ratio.mean()),
            "n_orig_sr_values": int(df.orig_sr.nunique()),
        })
        for col, title in (("duration_s", "Durée (s)"), ("rms", "Volume RMS"),
                           ("silence_ratio", "Part de silence")):
            fig, ax = plt.subplots()
            for lab, name in ((0, "normal"), (1, "abnormal")):
                ax.hist(df.loc[df.label == lab, col], bins=40, alpha=0.6, label=name)
            ax.set_title(title)
            ax.legend()
            save_fig(fig, f"plots/hist_{col}.png")

        # ---- 3. Doublons exacts
        n_exact = int(df.md5.duplicated(keep=False).sum())
        mlflow.log_metric("n_exact_duplicates", n_exact)

        # ---- 4. Quasi-doublons -> pseudo-patients (group_id)
        emb = StandardScaler().fit_transform(df[emb_cols])
        nn = NearestNeighbors(n_neighbors=2, metric="cosine").fit(emb)
        
        dist, idx = nn.kneighbors(emb)
        sim = 1 - dist[:, 1]

        df["nn_similarity"] = sim
        df["nn_index"] = idx[:, 1]

        # ---- Courbe interactive de similarité dans MLflow
        # Tri des similarités de la plus faible à la plus élevée
        sim_sorted = np.sort(sim)

        for i, value in enumerate(sim_sorted):
            mlflow.log_metric(
                "similarity_sorted",
                float(value),
                step=i
            )
            mlflow.log_metric(
                "similarity_threshold",
                float(args.near_dup_threshold),
                step=i
            )


        fig, ax = plt.subplots()
        ax.hist(sim, bins=50)
        ax.axvline(args.near_dup_threshold, color="red")
        ax.set_title("Similarité avec le voisin le plus proche (ligne rouge = seuil)")
        save_fig(fig, "plots/nearest_neighbor_similarity.png")

        mask = sim >= args.near_dup_threshold
        rows_i = np.arange(len(df))[mask]
        cols_i = idx[mask, 1]
        graph = coo_matrix((np.ones(len(rows_i)), (rows_i, cols_i)),
                           shape=(len(df), len(df)))
        n_groups, group_id = connected_components(graph, directed=False)
        df["group_id"] = group_id
        sizes = df.groupby("group_id").size()
        # conflit = un même groupe contient des labels différents
        conflicts = int((df.groupby("group_id").label.nunique() > 1).sum())
        mlflow.log_metrics({
            "n_near_dup_pairs": int(mask.sum()),
            "n_groups": int(n_groups),
            "largest_group_size": int(sizes.max()),
            "n_groups_with_label_conflict": conflicts,
        })

        # ---- 4b. Identifiant patient lu dans le nom de fichier (prioritaire)
        df["group_id_audio"] = df["group_id"]

        # famille de noms = source probable des enregistrements
        def source_of(name):
            stem = Path(name).stem
            if re.match(r"^\d+_\d+_", stem):
                return "id_ts_pos"
            if re.match(r"^[a-zA-Z]\d+", stem):
                return "letter_" + stem[0].lower()
            if re.match(r"^\d+$", stem):
                return "numeric_ts"
            return "other"

        df["source"] = df.path.map(lambda p: source_of(Path(p).name))
        by_source = df.groupby("source").label.agg(["count", "mean"])
        for s, r in by_source.iterrows():
            mlflow.log_metric(f"n_files_{s}", int(r["count"]))
            mlflow.log_metric(f"abnormal_rate_{s}", float(r["mean"]))

        if args.group_regex:
            rx = re.compile(args.group_regex)

            def parse_id(p):
                m = rx.match(Path(p).name)
                return m.group(1) if m else None

            df["patient_id"] = df.path.map(parse_id)
            n_unmatched = int(df.patient_id.isna().sum())
            # on fusionne deux sources d'information dans un même graphe :
            #  - fichiers qui ont le même id patient (nom de fichier)
            #  - fichiers audio quasi identiques (proxy)
            anchor = df.index.to_series().groupby(df.patient_id).transform("first")
            m = anchor.notna().values
            all_r = np.concatenate([rows_i, np.arange(len(df))[m]])
            all_c = np.concatenate([cols_i, anchor[m].astype(int).values])
            g2 = coo_matrix((np.ones(len(all_r)), (all_r, all_c)),
                            shape=(len(df), len(df)))
            _, merged = connected_components(g2, directed=False)
            df["group_id"] = merged

            per_patient = df.groupby("group_id").size()
            both = int((df.groupby("group_id").label.nunique() > 1).sum())
            mlflow.log_metrics({
                "n_files_without_patient_id": n_unmatched,
                "n_patients": int(df.group_id.nunique()),
                "files_per_patient_mean": float(per_patient.mean()),
                "files_per_patient_max": int(per_patient.max()),
                "n_patients_in_both_classes": both,
            })
            # vérification croisée : les quasi-doublons audio ont-ils le même id patient ?
            a = df.patient_id.iloc[rows_i].values
            b = df.patient_id.iloc[cols_i].values
            valid = pd.notna(a) & pd.notna(b)
            if valid.any():
                mlflow.log_metric("near_dup_pairs_same_patient_ratio",
                                  float(np.mean(a[valid] == b[valid])))

        # ---- 4c. Paires quasi identiques à inspecter / écouter -> artefact MLflow
        pairs = df.loc[mask, ["path", "label", "source", "nn_similarity", "nn_index"]].copy()
        nb = pairs.nn_index.values
        pairs["neighbor_path"] = df.path.iloc[nb].values
        pairs["neighbor_label"] = df.label.iloc[nb].values
        pairs["neighbor_source"] = df.source.iloc[nb].values
        pairs["label_conflict"] = pairs.label != pairs.neighbor_label
        pairs["same_filename"] = (pairs.path.map(lambda p: Path(p).name).values
                                  == pairs.neighbor_path.map(lambda p: Path(p).name).values)
        pairs.to_csv("near_dup_pairs.csv", index=False)
        mlflow.log_artifact("near_dup_pairs.csv")
        names = df.path.map(lambda p: Path(p).name)
        mlflow.log_metrics({
            "n_near_dup_label_conflicts": int(pairs.label_conflict.sum()),
            "n_filenames_in_both_classes": int((df.assign(name=names).groupby("name").label.nunique() > 1).sum()),
        })

        # ---- 5. Sauvegarde du rapport (réutilisé par l'étape 2)
        out = Path("data_mining_report.csv")
        df.drop(columns=emb_cols).to_csv(out, index=False)
        mlflow.log_artifact(str(out))
        print("Rapport :", out.resolve())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True, help="dossier contenant normal/ et abnormal/")
    ap.add_argument("--experiment", default="pcg-data-mining")
    ap.add_argument("--near-dup-threshold", type=float, default=0.98,
                    help="similarité cosinus au-dessus de laquelle 2 fichiers = même groupe")
    ap.add_argument("--min-duration", type=float, default=1.0)
    ap.add_argument("--group-regex", default=None,
                    help=r"regex avec 1 groupe capturant l'id patient dans le nom, ex. '^(\d+)_'")
    main(ap.parse_args())