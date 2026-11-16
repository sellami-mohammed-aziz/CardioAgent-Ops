from pathlib import Path
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from torchvision import models, transforms
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)



# CONFIGURATION


import os
import mlflow

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "processed"
MODEL_DIR = BASE_DIR / "models"

MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
MLFLOW_EXPERIMENT = "cardio_audio_benchmark"
RANDOM_SEED = 42

torch.manual_seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
mlflow.set_experiment(MLFLOW_EXPERIMENT)

BATCH_SIZE = 32
EPOCHS = 10
LEARNING_RATE = 0.0001

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("=" * 60)
print("RESNET TRANSFER LEARNING")
print("=" * 60)
print(f"Device : {DEVICE}")

if torch.cuda.is_available():
    print(f"GPU    : {torch.cuda.get_device_name(0)}")



# CHARGEMENT DES DONNÉES


X_train = np.load(DATA_DIR / "X_DL_train.npy")
X_test = np.load(DATA_DIR / "X_DL_test.npy")

y_train = np.load(DATA_DIR / "y_train.npy")
y_test = np.load(DATA_DIR / "y_test.npy")

X_train, X_val, y_train, y_val = train_test_split(
    X_train, y_train,
    test_size=0.15,
    stratify=y_train,
    random_state=RANDOM_SEED
)

print("\nDonnées originales :")
print("X_train :", X_train.shape)
print("X_val   :", X_val.shape)
print("X_train :", X_train.shape)
print("X_test  :", X_test.shape)



# NORMALISATION


train_mean = X_train.mean()
train_std = X_train.std()

X_train = (X_train - train_mean) / (train_std + 1e-8)
X_test = (X_test - train_mean) / (train_std + 1e-8)
X_val = (X_val - train_mean) / (train_std + 1e-8)



# CONVERSION MFCC → IMAGE


# (N, 13, 640)
# ↓
# (N, 1, 13, 640)

X_train = torch.tensor(X_train, dtype=torch.float32).unsqueeze(1)
X_test = torch.tensor(X_test, dtype=torch.float32).unsqueeze(1)
X_val = torch.tensor(X_val, dtype=torch.float32).unsqueeze(1)

print("\nAprès ajout du canal :")
print("X_train :", X_train.shape)
print("X_test  :", X_test.shape)



# RESIZE 224 × 224


resize = transforms.Resize((224, 224))

X_train_resized = resize(X_train)
X_test_resized = resize(X_test)

# ResNet attend 3 canaux RGB.
# Notre MFCC possède 1 seul canal.
# On répète donc le canal 3 fois.

X_train_resized = X_train_resized.repeat(1, 3, 1, 1)
X_test_resized = X_test_resized.repeat(1, 3, 1, 1)
X_val_resized = resize(X_val)
X_val_resized = X_val_resized.repeat(1, 3, 1, 1)

print("\nFormat final pour ResNet :")
print("X_train :", X_train_resized.shape)
print("X_test  :", X_test_resized.shape)



# DATASETS / DATALOADERS


train_dataset = TensorDataset(
    X_train_resized,
    torch.tensor(y_train, dtype=torch.long)
)

test_dataset = TensorDataset(
    X_test_resized,
    torch.tensor(y_test, dtype=torch.long)
)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False
)

val_dataset = TensorDataset(
    X_val_resized,
    torch.tensor(y_val, dtype=torch.long)
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False
)



# MODÈLE RESNET18


print("\nChargement de ResNet18 pré-entraîné...")

model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)

# On garde les couches convolutives pré-entraînées
# et on remplace uniquement la couche finale.

num_features = model.fc.in_features

model.fc = nn.Linear(num_features, 2)

model = model.to(DEVICE)



# CLASS WEIGHTS


class_counts = np.bincount(y_train)

class_weights = len(y_train) / (
    len(class_counts) * class_counts
)

class_weights = torch.tensor(
    class_weights,
    dtype=torch.float32
).to(DEVICE)

print("\nClass weights :", class_weights)



# LOSS + OPTIMIZER


criterion = nn.CrossEntropyLoss(
    weight=class_weights
)

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)


mlflow.start_run(run_name="ResNet_Transfer")   # "Transformer" / "CNN" pour les autres
mlflow.log_params({
    "model_type": "transformer_cnn",
    "stage": "v4_optuna",  

    # Pipeline
    "seuil_optimise": True,
    "augmentation": True,
    "class_weight": "balanced",

    # Hyperparamètres (mêmes noms partout, NaN si absent)
    "learning_rate": LEARNING_RATE,
    "dropout": 0.3,
    "nhead": 8,
    "noise_std": 0.05,
    "shift_max": 40,
    "batch_size": BATCH_SIZE,
    "epochs": EPOCHS,
    "seed": RANDOM_SEED,
})
# ENTRAÎNEMENT


start_time = time.time()

for epoch in range(EPOCHS):

    model.train()

    running_loss = 0.0
    correct = 0
    total = 0

    for X_batch, y_batch in train_loader:

        X_batch = X_batch.to(DEVICE)
        y_batch = y_batch.to(DEVICE)

        optimizer.zero_grad()

        outputs = model(X_batch)

        loss = criterion(outputs, y_batch)

        loss.backward()

        optimizer.step()

        running_loss += loss.item()

        _, predicted = torch.max(outputs, 1)

        total += y_batch.size(0)
        correct += (predicted == y_batch).sum().item()

    train_accuracy = correct / total

    print(
        f"Epoch [{epoch + 1}/{EPOCHS}] "
        f"Loss: {running_loss / len(train_loader):.4f} "
        f"Accuracy: {train_accuracy:.4f}"
    )
    mlflow.log_metrics({
    "train_loss": running_loss / len(train_loader),
    "train_accuracy": train_accuracy,
}, step=epoch)


training_time = time.time() - start_time



# ÉVALUATION (probabilités + seuil optimisé)


def get_probs(loader):
    model.eval()
    all_probs, all_labels = [], []
    with torch.no_grad():
        for X_batch, y_batch in loader:
            X_batch = X_batch.to(DEVICE)
            probs = torch.softmax(model(X_batch), dim=1)[:, 1]
            all_probs.extend(probs.cpu().numpy())
            all_labels.extend(y_batch.numpy())
    return np.array(all_probs), np.array(all_labels)


val_probs, val_labels = get_probs(val_loader)


best_t, best_f1_val = 0.5, f1_score(val_labels, (val_probs >= 0.5).astype(int))
for t in np.arange(0.05, 0.90, 0.01):
    f1 = f1_score(val_labels, (val_probs >= t).astype(int))
    if f1 > best_f1_val:
        best_t, best_f1_val = t, f1

print(f"\nSeuil optimal (val) : {best_t:.2f} → F1 val = {best_f1_val:.4f}")


test_probs, test_labels = get_probs(test_loader)
all_predictions = (test_probs >= best_t).astype(int)
all_labels = test_labels


# MÉTRIQUES


accuracy = accuracy_score(
    all_labels,
    all_predictions
)

precision = precision_score(
    all_labels,
    all_predictions,
    pos_label=1,
    zero_division=0
)

recall = recall_score(
    all_labels,
    all_predictions,
    pos_label=1,
    zero_division=0
)

f1 = f1_score(
    all_labels,
    all_predictions,
    pos_label=1,
    zero_division=0
)

cm = confusion_matrix(
    all_labels,
    all_predictions
)
tn, fp, fn, tp = cm.ravel()
mlflow.log_params({"decision_threshold": float(best_t)})
mlflow.log_metrics({
    "f1_val_tuned": best_f1_val,
})
mlflow.log_metrics({
    "accuracy": accuracy,
    "precision": precision,
    "recall": recall,
    "f1_score": f1,
    "train_time_sec": training_time,   
    "test_tn": int(tn),
    "test_fp": int(fp),
    "test_fn": int(fn),
    "test_tp": int(tp),
})



# AFFICHAGE


print("\n" + "=" * 60)
print("RÉSULTATS RESNET18")
print("=" * 60)

print(f"Training time : {training_time:.2f} s")
print(f"Accuracy      : {accuracy:.4f}")
print(f"Precision     : {precision:.4f}")
print(f"Recall        : {recall:.4f}")
print(f"F1-score      : {f1:.4f}")

print("\nConfusion Matrix :")
print(cm)

print("\nClassification Report :")
print(
    classification_report(
        all_labels,
        all_predictions,
        target_names=["normal", "abnormal"],
        zero_division=0
    )
)



# SAUVEGARDE


MODEL_DIR.mkdir(exist_ok=True)

torch.save(
    {
        "model_state_dict": model.state_dict(),
        "decision_threshold": float(best_t),
        "train_mean": float(train_mean),
        "train_std": float(train_std),
        "input_shape": list(X_train_resized.shape[1:]),
        "classes": {
            "normal": 0,
            "abnormal": 1
        }
    },
    MODEL_DIR / "resnet_transfer.pth"
)

print("\nModèle sauvegardé :")
print(MODEL_DIR / "resnet_transfer.pth")
mlflow.log_artifact(str(MODEL_DIR / "resnet_transfer.pth")) 
mlflow.end_run()