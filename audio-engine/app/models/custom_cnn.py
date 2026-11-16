import time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
import os
import mlflow
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)


# 1. CONFIGURATION

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "processed"
MODEL_DIR = BASE_DIR / "models"

BATCH_SIZE = 32
EPOCHS = 30
LEARNING_RATE = 0.001
MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
MLFLOW_EXPERIMENT = "cardio_audio_benchmark"
RANDOM_SEED = 42

torch.manual_seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)
mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
mlflow.set_experiment(MLFLOW_EXPERIMENT)

# 2. DEVICE

if torch.cuda.is_available():
    DEVICE = torch.device("cuda")
else:
    DEVICE = torch.device("cpu")

print("\n========================================")
print("             CUSTOM CNN")
print("========================================")

print("\nDevice :", DEVICE)

if torch.cuda.is_available():
    print("GPU :", torch.cuda.get_device_name(0))


# 3. CHARGEMENT DES DONNÉES

print("\n========================================")
print("       CHARGEMENT DES DONNÉES")
print("========================================")

X_train = np.load(DATA_DIR / "X_DL_train.npy")
X_test = np.load(DATA_DIR / "X_DL_test.npy")

y_train = np.load(DATA_DIR / "y_train.npy")
y_test = np.load(DATA_DIR / "y_test.npy")

print("\nX_train :", X_train.shape)
print("X_test  :", X_test.shape)

print("y_train :", y_train.shape)
print("y_test  :", y_test.shape)

# 4. NORMALISATION DES MFCC

mean = X_train.mean()
std = X_train.std()

X_train = (X_train - mean) / (std + 1e-8)
X_test = (X_test - mean) / (std + 1e-8)

# 5. AJOUT DU CANAL
X_train = X_train[:, np.newaxis, :, :]
X_test = X_test[:, np.newaxis, :, :]

print("\nAprès ajout du canal :")
print("X_train :", X_train.shape)
print("X_test  :", X_test.shape)



# 6. CONVERSION PYTORCH
X_train_tensor = torch.tensor(
    X_train,
    dtype=torch.float32
)

X_test_tensor = torch.tensor(
    X_test,
    dtype=torch.float32
)

y_train_tensor = torch.tensor(
    y_train,
    dtype=torch.long
)

y_test_tensor = torch.tensor(
    y_test,
    dtype=torch.long
)


# 7. DATASETS ET DATALOADERS
train_dataset = TensorDataset(
    X_train_tensor,
    y_train_tensor
)

test_dataset = TensorDataset(
    X_test_tensor,
    y_test_tensor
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



# 8. CUSTOM CNN


class CustomCNN(nn.Module):

    def __init__(self):
        super().__init__()

        self.features = nn.Sequential(

            # ------------------------------------------------
            # Bloc 1
            # ------------------------------------------------

            nn.Conv2d(
                in_channels=1,
                out_channels=16,
                kernel_size=3,
                padding=1
            ),

            nn.BatchNorm2d(16),
            nn.ReLU(),

            nn.MaxPool2d(
                kernel_size=2
            ),

            # ------------------------------------------------
            # Bloc 2
            # ------------------------------------------------

            nn.Conv2d(
                in_channels=16,
                out_channels=32,
                kernel_size=3,
                padding=1
            ),

            nn.BatchNorm2d(32),
            nn.ReLU(),

            nn.MaxPool2d(
                kernel_size=2
            ),

            # ------------------------------------------------
            # Bloc 3
            # ------------------------------------------------

            nn.Conv2d(
                in_channels=32,
                out_channels=64,
                kernel_size=3,
                padding=1
            ),

            nn.BatchNorm2d(64),
            nn.ReLU(),

            nn.AdaptiveAvgPool2d(
                (1, 1)
            )
        )

        self.classifier = nn.Sequential(

            nn.Flatten(),

            nn.Dropout(0.3),

            nn.Linear(
                64,
                32
            ),

            nn.ReLU(),

            nn.Dropout(0.3),

            nn.Linear(
                32,
                2
            )
        )

    def forward(self, x):

        x = self.features(x)

        x = self.classifier(x)

        return x



# 9. CREATION DU MODELE


model = CustomCNN().to(DEVICE)

print("\n========================================")
print("       ARCHITECTURE DU CNN")
print("========================================")

print(model)



# 10. POIDS DES CLASSES


normal_count = np.sum(y_train == 0)
abnormal_count = np.sum(y_train == 1)

total = normal_count + abnormal_count

weight_normal = total / (2 * normal_count)
weight_abnormal = total / (2 * abnormal_count)

class_weights = torch.tensor(
    [weight_normal, weight_abnormal],
    dtype=torch.float32
).to(DEVICE)

print("\nClass weights :")
print("Normal   :", weight_normal)
print("Abnormal :", weight_abnormal)



# 11. LOSS + OPTIMIZER


criterion = nn.CrossEntropyLoss(
    weight=class_weights
)

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)
mlflow.start_run(run_name="CustomCNN")   # "Transformer" / "CNN" pour les autres
mlflow.log_params({
    "model_type": "CustomCNN",        
    "epochs": EPOCHS,
    "learning_rate": LEARNING_RATE,
    "batch_size": BATCH_SIZE,
    "class_weight": "balanced",
    "device": str(DEVICE),
})


# 12. ENTRAINEMENT


print("\n========================================")
print("          ENTRAINEMENT")
print("========================================")

start_time = time.time()

for epoch in range(EPOCHS):

    model.train()

    running_loss = 0.0
    correct = 0
    total_samples = 0

    for X_batch, y_batch in train_loader:

        X_batch = X_batch.to(DEVICE)
        y_batch = y_batch.to(DEVICE)

        # Remise à zéro des gradients
        optimizer.zero_grad()

        # Forward
        outputs = model(X_batch)

        # Loss
        loss = criterion(
            outputs,
            y_batch
        )

        # Backpropagation
        loss.backward()

        # Mise à jour des poids
        optimizer.step()

        # Statistiques
        running_loss += loss.item() * X_batch.size(0)

        predictions = torch.argmax(
            outputs,
            dim=1
        )

        correct += (
            predictions == y_batch
        ).sum().item()

        total_samples += y_batch.size(0)

    epoch_loss = running_loss / total_samples
    epoch_accuracy = correct / total_samples

    print(
        f"Epoch [{epoch + 1:02d}/{EPOCHS}] "
        f"Loss: {epoch_loss:.4f} "
        f"Accuracy: {epoch_accuracy:.4f}"
    )
    mlflow.log_metrics({
    "train_loss": epoch_loss,
    "train_accuracy": epoch_accuracy,
}, step=epoch)


train_time = time.time() - start_time



# 13. EVALUATION


print("\n========================================")
print("          EVALUATION TEST")
print("========================================")

model.eval()

all_predictions = []
all_labels = []

with torch.no_grad():

    for X_batch, y_batch in test_loader:

        X_batch = X_batch.to(DEVICE)

        outputs = model(X_batch)

        predictions = torch.argmax(
            outputs,
            dim=1
        )

        all_predictions.extend(
            predictions.cpu().numpy()
        )

        all_labels.extend(
            y_batch.numpy()
        )


y_pred = np.array(all_predictions)
y_true = np.array(all_labels)



# 14. METRIQUES


accuracy = accuracy_score(
    y_true,
    y_pred
)

precision = precision_score(
    y_true,
    y_pred,
    pos_label=1,
    zero_division=0
)

recall = recall_score(
    y_true,
    y_pred,
    pos_label=1,
    zero_division=0
)

f1 = f1_score(
    y_true,
    y_pred,
    pos_label=1,
    zero_division=0
)

cm = confusion_matrix(
    y_true,
    y_pred
)
tn, fp, fn, tp = cm.ravel()

mlflow.log_metrics({
    "accuracy": accuracy,
    "precision": precision,
    "recall": recall,
    "f1_score": f1,
    "train_time_sec": train_time,   # CNN : train_time
    "test_tn": int(tn),
    "test_fp": int(fp),
    "test_fn": int(fn),
    "test_tp": int(tp),
})



# 15. AFFICHAGE


print("\nTemps d'entraînement :")
print(f"{train_time:.2f} secondes")

print("\nMetrics :")

print(f"Accuracy  : {accuracy:.4f}")
print(f"Precision : {precision:.4f}")
print(f"Recall    : {recall:.4f}")
print(f"F1-score  : {f1:.4f}")

print("\nConfusion Matrix :")
print(cm)

print("\nClassification Report :")

print(
    classification_report(
        y_true,
        y_pred,
        target_names=[
            "Normal",
            "Abnormal"
        ],
        zero_division=0
    )
)



# 16. SAUVEGARDE DU MODELE


MODEL_DIR.mkdir(
    parents=True,
    exist_ok=True
)

model_path = MODEL_DIR / "custom_cnn.pth"

torch.save(
    {
        "model_state_dict": model.state_dict(),
        "mean": float(mean),
        "std": float(std),
        "class_weights": class_weights.cpu().tolist(),
        "input_shape": [1, 13, 640],
    },
    model_path
)

print("\n========================================")
print("       MODELE SAUVEGARDE")
print("========================================")

print("Fichier :", model_path)

print("\n========================================")
print("             TERMINE")
print("========================================")

mlflow.log_artifact(str(MODEL_DIR / "custom_cnn.pth"))   
mlflow.end_run()