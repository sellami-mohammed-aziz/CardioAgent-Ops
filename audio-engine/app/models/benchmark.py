import os
import time
from pathlib import Path

import numpy as np

import mlflow
import mlflow.sklearn

from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)


# ============================================================
# 1. CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "processed"

# MLflow : localhost en dev, "http://mlflow-server:5000" dans Docker
MLFLOW_TRACKING_URI = os.getenv(
    "MLFLOW_TRACKING_URI",
    "http://localhost:5000"
)

MLFLOW_EXPERIMENT = "cardio_audio_benchmark"
RANDOM_STATE = 42

mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
mlflow.set_experiment(MLFLOW_EXPERIMENT)


# ============================================================
# 2. CHARGEMENT DES DONNÉES
# ============================================================

X_train = np.load(DATA_DIR / "X_classical_train.npy")
X_test = np.load(DATA_DIR / "X_classical_test.npy")

y_train = np.load(DATA_DIR / "y_train.npy")
y_test = np.load(DATA_DIR / "y_test.npy")


# ============================================================
# 3. MODÈLES
# ============================================================

models = {

    "Decision Tree": (
        DecisionTreeClassifier(
            random_state=RANDOM_STATE,
            class_weight="balanced"
        ),
        {
            "model_type": "DecisionTree",
            "class_weight": "balanced",
            "criterion": "gini",
        },
    ),

    "SVM": (
        SVC(
            kernel="rbf",
            probability=True,
            class_weight="balanced",
            random_state=RANDOM_STATE
        ),
        {
            "model_type": "SVM",
            "kernel": "rbf",
            "class_weight": "balanced",
            "probability": True,
        },
    ),
}


# ============================================================
# 4. INFORMATIONS DATASET
# ============================================================

print("\n========================================")
print("   CLASSICAL ML BENCHMARK + MLFLOW")
print("========================================")

print("\nMLflow tracking URI :", MLFLOW_TRACKING_URI)
print("MLflow experiment   :", MLFLOW_EXPERIMENT)

print("\nDataset :")
print("X_train :", X_train.shape)
print("X_test  :", X_test.shape)
print("y_train :", y_train.shape)
print("y_test  :", y_test.shape)

print("\nClasses (train) :")
print("Normal   :", np.sum(y_train == 0))
print("Abnormal :", np.sum(y_train == 1))

print("\nClasses (test) :")
print("Normal   :", np.sum(y_test == 0))
print("Abnormal :", np.sum(y_test == 1))


# ============================================================
# 5. ENTRAÎNEMENT + ÉVALUATION + MLFLOW
# ============================================================

results = {}

for name, (model, params) in models.items():

    print("\n")
    print("========================================")
    print(f"       {name.upper()}")
    print("========================================")

    with mlflow.start_run(run_name=name):

        # ---------------- Paramètres ----------------

        mlflow.log_params(params)

        # ---------------- Train ----------------

        start_time = time.time()
        model.fit(X_train, y_train)
        train_time = time.time() - start_time

        # ---------------- Prédiction ----------------

        y_pred = model.predict(X_test)

        # ---------------- Métriques ----------------

        accuracy = accuracy_score(y_test, y_pred)

        precision = precision_score(
            y_test, y_pred, pos_label=1, zero_division=0
        )

        recall = recall_score(
            y_test, y_pred, pos_label=1, zero_division=0
        )

        f1 = f1_score(
            y_test, y_pred, pos_label=1, zero_division=0
        )

        cm = confusion_matrix(y_test, y_pred)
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

        tn, fp, fn, tp = cm.ravel()

        # ---------------- Log MLflow ----------------

        mlflow.log_metrics({
            "accuracy": accuracy,
            "precision": precision,
            "recall": recall,               
            "f1_score": f1,
            "train_time_sec": train_time,
            "test_tn": tn,
            "test_fp": fp,
            "test_fn": fn,
            "test_tp": tp,
        })

        mlflow.sklearn.log_model(
            model,
            artifact_path="model",
            registered_model_name=f"cardio_{name.lower().replace(' ', '_')}",
        )

        # ---------------- Sauvegarde locale ----------------

        results[name] = {
            "model": model,
            "accuracy": accuracy,
            "precision": precision,
            "recall": recall,
            "f1_score": f1,
            "train_time_sec": train_time,
            "confusion_matrix": cm,
            "run_id": mlflow.active_run().info.run_id,
        }

        # ---------------- Affichage ----------------

        print("\nMLflow run ID :", results[name]["run_id"])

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
                y_test,
                y_pred,
                target_names=["Normal", "Abnormal"],
                zero_division=0,
            )
        )


# ============================================================
# 6. COMPARAISON FINALE
# ============================================================

print("\n\n========================================")
print("       COMPARAISON FINALE")
print("========================================")

header = (
    f"\n{'Model':<20}"
    f"{'Accuracy':<12}"
    f"{'Precision':<12}"
    f"{'Recall':<12}"
    f"{'F1-score':<12}"
    f"{'Train Time':<12}"
)

print(header)
print("-" * 80)

for name, result in results.items():
    print(
        f"{name:<20}"
        f"{result['accuracy']:<12.4f}"
        f"{result['precision']:<12.4f}"
        f"{result['recall']:<12.4f}"
        f"{result['f1_score']:<12.4f}"
        f"{result['train_time_sec']:<12.2f}"
    )


# ============================================================
# 7. SÉLECTION DU MEILLEUR MODÈLE (RECALL)
# ============================================================

# Le critère imposé : maximiser le rappel sur la classe pathologique
# (ne pas rater un patient malade)

best_name = max(results, key=lambda k: results[k]["recall"])
best = results[best_name]

print("\n========================================")
print("       MEILLEUR MODELE (RECALL)")
print("========================================")

print(f"\nModèle     : {best_name}")
print(f"Recall     : {best['recall']:.4f}")
print(f"F1-score   : {best['f1_score']:.4f}")
print(f"Run MLflow : {best['run_id']}")

# Tag le run gagnant pour le retrouver facilement dans le registry
with mlflow.start_run(run_id=best["run_id"]):
    mlflow.set_tag("best_model", "true")
    mlflow.set_tag("selection_criterion", "recall")

print("\n========================================")
print("             TERMINE")
print("========================================")
