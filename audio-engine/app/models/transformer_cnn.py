from pathlib import Path
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split

import optuna
from optuna.pruners import MedianPruner

# CONFIGURATION
import os

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "processed"

RANDOM_SEED = 42
EPOCHS = 50

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

torch.manual_seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

print("=" * 60)
print("OPTUNA - RECHERCHE HYPERPARAMÈTRES TRANSFORMER-CNN")
print("=" * 60)
print(f"Device : {DEVICE}")


# ============================================================
# MODÈLE (dropout rendu paramétrable)
# ============================================================

class TransformerCNN(nn.Module):

    def __init__(self, n_mfcc=13, num_classes=2,
                 dropout=0.3, nhead=8, dim_feedforward=256):
        super().__init__()

        self.cnn = nn.Sequential(
            nn.Conv1d(n_mfcc, 32, kernel_size=5, padding=2),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(32, 64, kernel_size=5, padding=2),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm1d(128),
            nn.ReLU()
        )

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=128,
            nhead=nhead,               # ⭐ paramétré par Optuna
            dim_feedforward=dim_feedforward,  # ⭐ paramétré par Optuna
            dropout=dropout,           # ⭐ paramétré par Optuna
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=2)

        self.classifier = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(dropout),       # ⭐ paramétré par Optuna
            nn.Linear(64, num_classes)
        )

    def forward(self, x):
        x = self.cnn(x)
        x = x.transpose(1, 2)
        x = self.transformer(x)
        x = x.mean(dim=1)
        return self.classifier(x)


# ============================================================
# AUGMENTATION (intensité paramétrable)
# ============================================================

class AudioAugDataset(torch.utils.data.Dataset):
    def __init__(self, X, y, noise_std=0.05, shift_max=40):
        self.X, self.y = X, y
        self.noise_std = noise_std
        self.shift_max = shift_max

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        x = self.X[idx].clone()
        y = self.y[idx]

        if self.noise_std > 0:
            x = x + self.noise_std * torch.randn_like(x)

        if self.shift_max > 0:
            shift = int(torch.randint(-self.shift_max,
                                      self.shift_max + 1, (1,)))
            x = torch.roll(x, shifts=shift, dims=-1)

        return x, y


# ============================================================
# CHARGEMENT + SPLIT 
# ============================================================

X_train = np.load(DATA_DIR / "X_DL_train.npy")
X_test = np.load(DATA_DIR / "X_DL_test.npy")
y_train = np.load(DATA_DIR / "y_train.npy")
y_test = np.load(DATA_DIR / "y_test.npy")

X_train, X_val, y_train_np, y_val_np = train_test_split(
    X_train, y_train,
    test_size=0.15,
    stratify=y_train,
    random_state=RANDOM_SEED
)

train_mean = X_train.mean(axis=(0, 2), keepdims=True)
train_std = X_train.std(axis=(0, 2), keepdims=True)

X_train = (X_train - train_mean) / (train_std + 1e-8)
X_val = (X_val - train_mean) / (train_std + 1e-8)
X_test = (X_test - train_mean) / (train_std + 1e-8)

X_train = torch.tensor(X_train, dtype=torch.float32)
X_val = torch.tensor(X_val, dtype=torch.float32)
X_test = torch.tensor(X_test, dtype=torch.float32)

y_train_t = torch.tensor(y_train_np, dtype=torch.long)
y_val_t = torch.tensor(y_val_np, dtype=torch.long)

# Class weights (fixés, calculés une seule fois)
class_counts = np.bincount(y_train_np)
class_weights = torch.tensor(
    len(y_train_np) / (len(class_counts) * class_counts),
    dtype=torch.float32
).to(DEVICE)

val_loader = DataLoader(
    torch.utils.data.TensorDataset(X_val, y_val_t),
    batch_size=64, shuffle=False
)
test_loader = DataLoader(
    torch.utils.data.TensorDataset(X_test, torch.tensor(y_test, dtype=torch.long)),
    batch_size=64, shuffle=False
)


# ============================================================
# FONCTIONS AUXILIAIRES
# ============================================================

def get_probs(loader, model):
    model.eval()
    all_probs, all_labels = [], []
    with torch.no_grad():
        for X_batch, y_batch in loader:
            X_batch = X_batch.to(DEVICE)
            probs = torch.softmax(model(X_batch), dim=1)[:, 1]
            all_probs.extend(probs.cpu().numpy())
            all_labels.extend(y_batch.numpy())
    return np.array(all_probs), np.array(all_labels)


def best_threshold_f1(probs, labels):
    """Balayage du seuil sur le val → retourne (seuil, F1)."""
    best_t, best_f1 = 0.5, f1_score(labels, (probs >= 0.5).astype(int))
    for t in np.arange(0.05, 0.90, 0.01):
        f1 = f1_score(labels, (probs >= t).astype(int))
        if f1 > best_f1:
            best_t, best_f1 = t, f1
    return best_t, best_f1


# ============================================================
# OBJECTIF OPTUNA
# ============================================================

def objective(trial):

    # --------------------------------------------------------
    # ⭐ ESPACE DE RECHERCHE : Optuna choisit ces valeurs
    # --------------------------------------------------------
    lr = trial.suggest_float("lr", 1e-4, 3e-3, log=True)
    dropout = trial.suggest_float("dropout", 0.1, 0.5)
    nhead = trial.suggest_categorical("nhead", [4, 8, 16])
    dim_ff = trial.suggest_categorical("dim_feedforward", [128, 256, 512])
    noise_std = trial.suggest_float("noise_std", 0.0, 0.1)
    shift_max = trial.suggest_int("shift_max", 0, 80)
    batch_size = trial.suggest_categorical("batch_size", [16, 32, 64])
    weight_decay = trial.suggest_float("weight_decay", 1e-6, 1e-3, log=True)

    train_loader = DataLoader(
        AudioAugDataset(X_train, y_train_t,
                        noise_std=noise_std, shift_max=shift_max),
        batch_size=batch_size, shuffle=True
    )

    model = TransformerCNN(
        dropout=dropout, nhead=nhead, dim_feedforward=dim_ff
    ).to(DEVICE)

    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr,
                                 weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=EPOCHS
    )

    # ---------------- Entraînement avec élagage (pruning) ----------------
    for epoch in range(EPOCHS):
        model.train()
        for X_batch, y_batch in train_loader:
            X_batch, y_batch = X_batch.to(DEVICE), y_batch.to(DEVICE)
            optimizer.zero_grad()
            loss = criterion(model(X_batch), y_batch)
            loss.backward()
            optimizer.step()
        scheduler.step()

        # Évaluation val à chaque époque → pour élaguer les mauvais essais
        model.eval()
        correct, total = 0, 0
        with torch.no_grad():
            for X_batch, y_batch in val_loader:
                X_batch = X_batch.to(DEVICE)
                preds = torch.argmax(model(X_batch), dim=1)
                total += y_batch.size(0)
                correct += (preds.cpu() == y_batch).sum().item()
        val_acc = correct / total

        # Élagage : si l'essai est mauvais, Optuna l'arrête tôt
        trial.report(val_acc, epoch)
        if trial.should_prune():
            raise optuna.TrialPruned()

    # ---------------- Score final : F1 val avec seuil optimisé ----------------
    val_probs, val_labels = get_probs(val_loader, model)
    _, f1_val = best_threshold_f1(val_probs, val_labels)

    return f1_val


# ============================================================
# LANCEMENT DE L'OPTIMISATION
# ============================================================

study = optuna.create_study(
    direction="maximize",                # on veut le F1 le plus haut
    pruner=MedianPruner(n_startup_trials=5, n_warmup_steps=10),
    study_name="transformer_cnn_tuning"
)

print("\nDébut de l'optimisation (30 essais)...")
study.optimize(objective, n_trials=30, show_progress_bar=True)

# ============================================================
# RÉSULTATS
# ============================================================

print("\n" + "=" * 60)
print("MEILLEUR ESSAI")
print("=" * 60)

best = study.best_trial
print(f"F1 val : {best.value:.4f}")
print("Paramètres :")
for k, v in best.params.items():
    print(f"   {k:20s} = {v}")

optuna.importance.get_param_importances(study)

# Sauvegarde des meilleurs paramètres
import json
with open("best_params.json", "w") as f:
    json.dump(best.params, f, indent=4)
print("\nParamètres sauvegardés dans best_params.json")


# ============================================================
# ⭐ RÉENTRAÎNEMENT FINAL × 3 GRAINES + choix de la médiane
# ============================================================

params = best.params

print("\nRéentraînement final : 3 graines différentes...")

results = []

for seed in [42, 123, 2024]:

    print(f"\n--- Seed {seed} ---")
    start_time = time.time()

    # ⭐ Nouvelle graine = entraînement légèrement différent
    torch.manual_seed(seed)
    np.random.seed(seed)

    final_loader = DataLoader(
        AudioAugDataset(X_train, y_train_t,
                        noise_std=params["noise_std"],
                        shift_max=params["shift_max"]),
        batch_size=params["batch_size"], shuffle=True
    )

    final_model = TransformerCNN(
        dropout=params["dropout"],
        nhead=params["nhead"],
        dim_feedforward=params["dim_feedforward"]
    ).to(DEVICE)

    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.Adam(final_model.parameters(),
                                 lr=params["lr"],
                                 weight_decay=params["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=EPOCHS
    )

    for epoch in range(EPOCHS):
        final_model.train()
        for X_batch, y_batch in final_loader:
            X_batch, y_batch = X_batch.to(DEVICE), y_batch.to(DEVICE)
            optimizer.zero_grad()
            loss = criterion(final_model(X_batch), y_batch)
            loss.backward()
            optimizer.step()
        scheduler.step()
        print(f"  Epoch {epoch + 1}/{EPOCHS}", end="\r")

    training_time = time.time() - start_time

    # Seuil sur val (toujours le même val, inchangé)
    val_probs, val_labels = get_probs(val_loader, final_model)
    best_t, best_f1_val = best_threshold_f1(val_probs, val_labels)

    # Évaluation test
    test_probs, test_labels = get_probs(test_loader, final_model)
    test_pred = (test_probs >= best_t).astype(int)

    f1_test = f1_score(test_labels, test_pred)
    acc_test = (test_pred == test_labels).mean()

    print(f"\n  Seuil : {best_t:.2f} | F1 val : {best_f1_val:.4f} "
          f"| F1 TEST : {f1_test:.4f} | Acc TEST : {acc_test:.4f} "
          f"| Temps : {training_time:.0f} s")

    results.append({
        "seed": seed,
        "threshold": best_t,
        "f1_val": best_f1_val,
        "f1_test": f1_test,
        "acc_test": acc_test,
        "training_time": training_time,
        "model": final_model,          # on garde le modèle en mémoire
        "state_dict": final_model.state_dict()
    })


# ============================================================
# SYNTHÈSE : MÉDIANE + MEILLEUR MODÈLE SAUVEGARDÉ
# ============================================================

f1_tests = [r["f1_test"] for r in results]
median_f1 = float(np.median(f1_tests))

print("\n" + "=" * 60)
print("SYNTHÈSE DES 3 RUNS")
print("=" * 60)

for r in results:
    print(f"Seed {r['seed']:5d} → F1 test : {r['f1_test']:.4f}")

print(f"\nF1 test médian : {median_f1:.4f}")

# On sauvegarde le MEILLEUR des 3 (max F1 val, pas test)
best_run = max(results, key=lambda r: r["f1_val"])
print(f"Meilleur run : seed {best_run['seed']} "
      f"(F1 val {best_run['f1_val']:.4f}, F1 test {best_run['f1_test']:.4f})")


# SAUVEGARDE
MODEL_DIR = BASE_DIR / "models"
MODEL_DIR.mkdir(exist_ok=True)

torch.save(
    {
        "model_state_dict": best_run["state_dict"],
        "decision_threshold": float(best_run["threshold"]),
        "train_mean": float(train_mean),
        "train_std": float(train_std),
        "input_shape": [13, 640],
        "classes": {"normal": 0, "abnormal": 1},
        "best_params": params,
        "seed": best_run["seed"]
    },
    MODEL_DIR / "transformer_cnn_optuna.pth"
)

print("\nModèle sauvegardé :", MODEL_DIR / "transformer_cnn_optuna.pth")