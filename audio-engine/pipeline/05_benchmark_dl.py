"""
ÉTAPE 7 : BENCHMARK DEEP LEARNING SUR IMAGES DE CYCLES, tout dans MLflow.

Modèles : cnn (CNN 2D from scratch), resnet18 (transfer learning ImageNet), transformer (CNN 1D + Transformer
sur l'axe du temps ; l'image est lue comme 64 canaux de fréquence x 64 pas de temps).

Mêmes données et mêmes plis que le benchmark classique :
  cycle_images.npy + cycle_images_index.csv   (étape 5, --save-images)
  splits.csv                                   (étape 6)

Pour chaque pli k (jamais de cycle séparé de son enregistrement) :
  - entraînement sur les cycles des enregistrements hors pli k
  - validation interne = 10 % des enregistrements d'entraînement (par groupes) -> arrêt anticipé,
    on garde les poids de la meilleure époque (le pli de test n'est jamais utilisé pour choisir)
  - à chaque époque, au plus --max-cycles-per-rec cycles tirés par enregistrement
    (un long enregistrement ne domine pas, et l'entraînement reste rapide)
  - prédiction de TOUS les cycles du pli k, puis moyenne des probabilités par enregistrement

Sorties MLflow par modèle : mêmes métriques que le benchmark classique (AUC global, AUC moyen par source,
sensibilité à 90 % de spécificité...), courbes d'apprentissage, oof_dl_<modèle>.csv.

Test rapide (mesurer le temps) :
  python pipeline/05_benchmark_dl.py --models cnn --folds 0 --epochs 3
Benchmark complet :
  python pipeline/05_benchmark_dl.py --models cnn resnet18 transformer
"""
import argparse
import copy
import os
import time

import matplotlib
import mlflow
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import precision_recall_fscore_support, roc_auc_score, roc_curve
from sklearn.model_selection import GroupShuffleSplit

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


# ------------------------------------------------------------------ modèles
class CustomCNN(nn.Module):
    """CNN 2D : 4 blocs conv + BN + ReLU, pooling adaptatif, classifieur."""

    def __init__(self):
        super().__init__()

        def block(i, o, pool):
            layers = [nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU()]
            if pool:
                layers.append(nn.MaxPool2d(2))
            return nn.Sequential(*layers)

        self.features = nn.Sequential(block(1, 16, True), block(16, 32, True),
                                      block(32, 64, True), block(64, 64, False))
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.3),
                                  nn.Linear(64, 2))
        self.cam_layer = self.features[-1]        # couche utilisée plus tard pour Grad-CAM

    def forward(self, x):
        return self.head(self.features(x))


class ResNet18Img(nn.Module):
    """ResNet18 (poids ImageNet si disponibles) ; image 1 canal répétée sur 3 canaux, redimensionnée."""

    def __init__(self, pretrained=True, size=112):
        super().__init__()
        from torchvision.models import resnet18
        self.pretrained_loaded = False
        net = None
        if pretrained:
            try:
                from torchvision.models import ResNet18_Weights
                net = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
                self.pretrained_loaded = True
            except Exception as e:  # pas de réseau pour télécharger les poids
                print("poids ImageNet indisponibles, entraînement depuis zéro :", repr(e)[:120])
        if net is None:
            net = resnet18(weights=None)
        net.fc = nn.Linear(512, 2)
        self.net = net
        self.size = size
        self.cam_layer = net.layer4[-1]

    def forward(self, x):
        x = x.repeat(1, 3, 1, 1)
        if self.size != x.shape[-1]:
            x = F.interpolate(x, size=(self.size, self.size), mode="bilinear", align_corners=False)
        return self.net(x)


class TransformerCNN(nn.Module):
    """Axe des fréquences = canaux, axe du temps = séquence : conv 1D, puis encodeur Transformer."""

    def __init__(self, n_freq=64, n_time=64, d=64, heads=4, layers=2):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(n_freq, d, 5, padding=2), nn.BatchNorm1d(d), nn.ReLU(),
            nn.Conv1d(d, d, 5, padding=2), nn.BatchNorm1d(d), nn.ReLU())
        self.pos = nn.Parameter(torch.zeros(1, n_time, d))
        enc = nn.TransformerEncoderLayer(d_model=d, nhead=heads, dim_feedforward=2 * d,
                                         dropout=0.1, batch_first=True)
        self.encoder = nn.TransformerEncoder(enc, num_layers=layers)
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(d, 2))

    def forward(self, x):
        x = x.squeeze(1)                       # (B, freq, temps)
        x = self.conv(x).transpose(1, 2)       # (B, temps, d)
        x = self.encoder(x + self.pos)
        return self.head(x.mean(dim=1))


def build_model(name, a):
    if name == "cnn":
        return CustomCNN()
    if name == "resnet18":
        return ResNet18Img(pretrained=not a.no_pretrained, size=a.resnet_size)
    if name == "transformer":
        return TransformerCNN()
    raise ValueError(name)


DEFAULT_LR = {"cnn": 1e-3, "resnet18": 3e-4, "transformer": 5e-4}


# ------------------------------------------------------------------- données
def load_data(a):
    imgs = np.load(a.images)                                   # (N, 64, 64) uint8
    idx = pd.read_csv(a.index)
    assert len(imgs) == len(idx), (
        f"{a.images} ({len(imgs)}) et {a.index} ({len(idx)}) ne sont pas alignés : relance l'étape 5 avec --save-images")
    splits = pd.read_csv(a.splits)
    fold_col = f"fold_{a.seed}"
    assert fold_col in splits.columns, f"{fold_col} absent de {a.splits}"
    have = set(idx.path)
    missing = int((~splits.path.isin(have)).sum())
    if missing:
        print(f"attention : {missing} enregistrements de splits.csv n'ont aucune image, ils sont ignorés")
    splits = splits[splits.path.isin(have)].reset_index(drop=True)
    rec_pos = {p: i for i, p in enumerate(splits.path)}
    idx["rec_i"] = idx.path.map(rec_pos)
    keep = idx.rec_i.notna().values
    imgs = imgs[keep]
    idx = idx[keep].reset_index(drop=True)
    idx["rec_i"] = idx.rec_i.astype(int)
    return imgs, idx, splits, splits[fold_col].values


def to_tensor(batch, mean, std, device):
    x = torch.from_numpy(batch).float().div_(255.0)
    return ((x - mean) / std).unsqueeze(1).to(device)


def sample_epoch(recs, cycles_of, m, rng):
    sel = []
    for r in recs:
        c = cycles_of[r]
        sel.append(c if len(c) <= m else rng.choice(c, m, replace=False))
    return np.concatenate(sel)


@torch.no_grad()
def predict(model, imgs, ids, mean, std, device, bs):
    model.eval()
    out = []
    for i in range(0, len(ids), bs):
        xb = to_tensor(imgs[ids[i:i + bs]], mean, std, device)
        out.append(F.softmax(model(xb), dim=1)[:, 1].cpu().numpy())
    return np.concatenate(out) if out else np.array([])


def weighted_bce(p, y, ratio):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    w = np.where(y == 1, ratio, 1.0)
    return float(np.mean(-w * (y * np.log(p) + (1 - y) * np.log(1 - p))))


# ------------------------------------------------------------------ évaluation
def evaluate(src, y, p):
    out = {"auc_global": float(roc_auc_score(y, p))}
    per = []
    for s in np.unique(src):
        idx = src == s
        if idx.sum() >= 30 and len(np.unique(y[idx])) == 2:
            a = float(roc_auc_score(y[idx], p[idx]))
            out[f"auc_{s}"] = a
            per.append(a)
    out["auc_macro_sources"] = float(np.mean(per)) if per else float("nan")
    fpr, tpr, _ = roc_curve(y, p)
    out["sens_at_spec90"] = float(tpr[fpr <= 0.10].max())
    out["spec_at_sens90"] = float(1 - fpr[tpr >= 0.90].min())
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


# ------------------------------------------------------------- un pli, un modèle
def train_fold(name, k, imgs, rec_i, rec_y, grp, fold, cycles_of, a, device):
    rng = np.random.RandomState(a.seed + k)
    torch.manual_seed(a.seed + k)
    tr_rec = np.where(fold != k)[0]
    te_rec = np.where(fold == k)[0]
    tr_i, va_i = next(GroupShuffleSplit(n_splits=1, test_size=a.val_frac, random_state=k)
                      .split(tr_rec, rec_y[tr_rec], grp[tr_rec]))
    tr_set, va_set = tr_rec[tr_i], tr_rec[va_i]

    ratio = float((rec_y[tr_set] == 0).sum() / max(1, (rec_y[tr_set] == 1).sum()))
    sample = np.concatenate([cycles_of[r] for r in tr_set])
    s = imgs[rng.choice(sample, min(3000, len(sample)), replace=False)] / 255.0
    mean, std = float(s.mean()), float(s.std() + 1e-6)

    model = build_model(name, a).to(device)
    lr = a.lr or DEFAULT_LR[name]
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, a.epochs))
    crit = nn.CrossEntropyLoss(weight=torch.tensor([1.0, ratio], device=device))

    best, best_state, bad, hist = float("inf"), None, 0, []
    for epoch in range(a.epochs):
        model.train()
        ids = sample_epoch(tr_set, cycles_of, a.max_cycles_per_rec, rng)
        rng.shuffle(ids)
        run, n = 0.0, 0
        for i in range(0, len(ids), a.batch_size):
            b = ids[i:i + a.batch_size]
            if len(b) < 2:
                continue
            xb = to_tensor(imgs[b], mean, std, device)
            xb = torch.roll(xb, shifts=int(rng.randint(-3, 4)), dims=3)      # petit décalage de temps
            xb = xb + 0.05 * torch.randn_like(xb)
            yb = torch.from_numpy(rec_y[rec_i[b]]).long().to(device)
            opt.zero_grad()
            loss = crit(model(xb), yb)
            loss.backward()
            opt.step()
            run += loss.item() * len(b)
            n += len(b)
        sched.step()
        vids = sample_epoch(va_set, cycles_of, a.max_cycles_per_rec, np.random.RandomState(123))
        vloss = weighted_bce(predict(model, imgs, vids, mean, std, device, a.batch_size),
                             rec_y[rec_i[vids]], ratio)
        hist.append((run / max(1, n), vloss))
        mlflow.log_metric(f"fold{k}_train_loss", run / max(1, n), step=epoch)
        mlflow.log_metric(f"fold{k}_val_loss", vloss, step=epoch)
        print(f"  [{name}] pli {k} époque {epoch + 1}/{a.epochs} train {run / max(1, n):.4f} val {vloss:.4f}")
        if vloss < best - 1e-4:
            best, best_state, bad = vloss, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= a.patience:
                break
    model.load_state_dict(best_state)
    mlflow.log_metric(f"fold{k}_best_val_loss", best)
    mlflow.log_metric(f"fold{k}_epochs_run", len(hist))

    te_cycles = np.concatenate([cycles_of[r] for r in te_rec])
    p = predict(model, imgs, te_cycles, mean, std, device, a.batch_size)
    rec_p = pd.Series(p).groupby(rec_i[te_cycles]).mean()      # vote : moyenne des probabilités
    return rec_p, hist


def main(a):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("appareil :", device)
    imgs, idx, splits, fold = load_data(a)
    rec_i = idx.rec_i.values
    rec_y = splits.label.values.astype(int)
    src = splits.source.values
    grp = splits.group_id.values
    cycles_of = pd.Series(np.arange(len(rec_i))).groupby(rec_i).indices
    folds = a.folds if a.folds else sorted(int(f) for f in np.unique(fold))

    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000"))
    mlflow.set_experiment(a.experiment)

    with mlflow.start_run(run_name="07_dl_images"):
        mlflow.log_params({"seed": a.seed, "folds": ",".join(map(str, folds)), "epochs": a.epochs,
                           "batch_size": a.batch_size, "max_cycles_per_rec": a.max_cycles_per_rec,
                           "n_recordings": len(splits), "n_cycles": len(idx), "device": str(device),
                           "val_frac": a.val_frac, "patience": a.patience, "splits_file": a.splits})
        for name in a.models:
            with mlflow.start_run(run_name=f"dl_{name}", nested=True):
                t0 = time.time()
                mlflow.log_param("model", name)
                oof = np.full(len(splits), np.nan)
                curves = {}
                for k in folds:
                    rec_p, hist = train_fold(name, k, imgs, rec_i, rec_y, grp, fold, cycles_of, a, device)
                    oof[rec_p.index.values] = rec_p.values
                    curves[k] = hist
                done = ~np.isnan(oof)
                mlflow.log_metric("train_minutes", (time.time() - t0) / 60)
                if done.sum() and len(np.unique(rec_y[done])) == 2:
                    res = evaluate(src[done], rec_y[done], oof[done])
                    mlflow.log_metrics({k_: v for k_, v in res.items() if not np.isnan(v)})
                    print(name, {k_: round(v, 3) for k_, v in res.items()
                                 if not k_.startswith("auc_letter") and not k_.startswith("auc_id")
                                 and not k_.startswith("auc_numeric")})
                fig, ax = plt.subplots(figsize=(6, 4))
                for k, h in curves.items():
                    ax.plot([v for _, v in h], label=f"val pli {k}")
                    ax.plot([t for t, _ in h], "--", alpha=0.5)
                ax.set_xlabel("époque")
                ax.set_ylabel("perte (trait plein = validation, pointillé = entraînement)")
                ax.legend(fontsize=7)
                mlflow.log_figure(fig, "learning_curves.png")
                plt.close(fig)
                table = splits[["path", "label", "source", "group_id"]].copy()
                table["fold"] = fold
                table[f"proba_dl_{name}"] = oof
                table.to_csv(f"oof_dl_{name}.csv", index=False)
                mlflow.log_artifact(f"oof_dl_{name}.csv")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", default="cycle_images.npy")
    ap.add_argument("--index", default="cycle_images_index.csv")
    ap.add_argument("--splits", default="splits.csv")
    ap.add_argument("--experiment", default="pcg-dl-images")
    ap.add_argument("--models", nargs="+", default=["cnn", "resnet18", "transformer"],
                    choices=["cnn", "resnet18", "transformer"])
    ap.add_argument("--seed", type=int, default=42, help="colonne fold_<seed> de splits.csv")
    ap.add_argument("--folds", nargs="*", type=int, default=None, help="plis à exécuter (défaut : tous)")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--max-cycles-per-rec", type=int, default=8)
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--patience", type=int, default=4)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--resnet-size", type=int, default=112)
    ap.add_argument("--no-pretrained", action="store_true")
    main(ap.parse_args())