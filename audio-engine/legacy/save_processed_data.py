
import numpy as np
from sklearn.model_selection import train_test_split

from dataset_loader import load_dataset
from dl_features import load_dl_dataset


# ============================================================
# CONFIGURATION
# ============================================================

DATA_DIR = "data/raw/train"
OUTPUT_DIR = "data/processed"

RANDOM_STATE = 42
TEST_SIZE = 0.20


# ============================================================
# 1. CHARGEMENT DES DONNÉES
# ============================================================

print("\n========================================")
print("   CHARGEMENT DES DONNÉES")
print("========================================")

print("\n[1/2] Chargement des features classiques...")

X_classical, y_classical, files_classical = load_dataset(DATA_DIR)

print("\n[2/2] Chargement des features Deep Learning...")

X_DL, y_DL, files_DL = load_dl_dataset(DATA_DIR)


# ============================================================
# 2. VÉRIFICATION
# ============================================================

print("\n========================================")
print("       VERIFICATION")
print("========================================")

if len(y_classical) != len(y_DL):
    raise ValueError(
        "Le nombre de fichiers est différent entre "
        "les données classiques et Deep Learning."
    )

if not np.array_equal(y_classical, y_DL):
    raise ValueError(
        "Les labels classiques et Deep Learning ne correspondent pas."
    )

if files_classical != files_DL:
    raise ValueError(
        "L'ordre des fichiers est différent entre "
        "les deux représentations."
    )

print("Nombre total de fichiers :", len(y_classical))
print("X_classical :", X_classical.shape)
print("X_DL        :", X_DL.shape)
print("y           :", y_classical.shape)


# ============================================================
# 3. CRÉATION D'UN SEUL TRAIN / TEST SPLIT
# ============================================================

print("\n========================================")
print("       TRAIN / TEST SPLIT")
print("========================================")

indices = np.arange(len(y_classical))

train_indices, test_indices = train_test_split(
    indices,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE,
    stratify=y_classical
)


# ============================================================
# 4. APPLICATION DU MÊME SPLIT AUX 2 REPRÉSENTATIONS
# ============================================================

X_classical_train = X_classical[train_indices]
X_classical_test = X_classical[test_indices]

X_DL_train = X_DL[train_indices]
X_DL_test = X_DL[test_indices]

y_train = y_classical[train_indices]
y_test = y_classical[test_indices]

files_train = [files_classical[i] for i in train_indices]
files_test = [files_classical[i] for i in test_indices]


# ============================================================
# 5. CRÉATION DU DOSSIER DE SORTIE
# ============================================================

from pathlib import Path

output_path = Path(OUTPUT_DIR)
output_path.mkdir(parents=True, exist_ok=True)


# ============================================================
# 6. SAUVEGARDE
# ============================================================

print("\n========================================")
print("       SAUVEGARDE")
print("========================================")


# ---------- Données classiques ----------

np.save(
    output_path / "X_classical_train.npy",
    X_classical_train
)

np.save(
    output_path / "X_classical_test.npy",
    X_classical_test
)


# ---------- Données Deep Learning ----------

np.save(
    output_path / "X_DL_train.npy",
    X_DL_train
)

np.save(
    output_path / "X_DL_test.npy",
    X_DL_test
)


# ---------- Labels ----------

np.save(
    output_path / "y_train.npy",
    y_train
)

np.save(
    output_path / "y_test.npy",
    y_test
)


# ---------- Chemins des fichiers ----------

np.save(
    output_path / "files_train.npy",
    np.array(files_train, dtype=str)
)

np.save(
    output_path / "files_test.npy",
    np.array(files_test, dtype=str)
)


# ---------- Indices du split ----------

np.save(
    output_path / "train_indices.npy",
    train_indices
)

np.save(
    output_path / "test_indices.npy",
    test_indices
)


# ============================================================
# 7. RÉSUMÉ
# ============================================================

print("\n========================================")
print("       DATASET SAUVEGARDÉ")
print("========================================")

print("\nTrain :")
print("X_classical_train :", X_classical_train.shape)
print("X_DL_train        :", X_DL_train.shape)
print("y_train            :", y_train.shape)

print("\nTest :")
print("X_classical_test :", X_classical_test.shape)
print("X_DL_test        :", X_DL_test.shape)
print("y_test            :", y_test.shape)

print("\n===== TRAIN =====")
print("Normal   :", np.sum(y_train == 0))
print("Abnormal :", np.sum(y_train == 1))

print("\n===== TEST =====")
print("Normal   :", np.sum(y_test == 0))
print("Abnormal :", np.sum(y_test == 1))

print("\nFichiers sauvegardés dans :", OUTPUT_DIR)

print("\nContenu :")
for file in sorted(output_path.iterdir()):
    print(" -", file.name)

print("\n========================================")
print("          TERMINÉ")
print("========================================")
