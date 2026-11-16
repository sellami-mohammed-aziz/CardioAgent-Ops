import numpy as np
from sklearn.model_selection import train_test_split

from dl_features import load_dl_dataset


DATA_DIR = "data/raw/train"

# 1. Charger le dataset Deep Learning
X_DL, y_DL, files = load_dl_dataset(DATA_DIR)

# 2. Créer le split Train / Test

indices = np.arange(len(y_DL))

train_indices, test_indices = train_test_split(
    indices,
    test_size=0.20,
    random_state=42,
    stratify=y_DL
)

# 3. Créer les données Train / Test
X_DL_train = X_DL[train_indices]
X_DL_test = X_DL[test_indices]

y_DL_train = y_DL[train_indices]
y_DL_test = y_DL[test_indices]

files_train = [files[i] for i in train_indices]
files_test = [files[i] for i in test_indices]


# 4. Afficher les résultats
print("\n==============================")
print("   DEEP LEARNING TRAIN / TEST")
print("==============================")

print("\nDataset complet :")
print("X_DL :", X_DL.shape)
print("y_DL :", y_DL.shape)

print("\nTrain :")
print("X_DL_train :", X_DL_train.shape)
print("y_DL_train :", y_DL_train.shape)

print("\nTest :")
print("X_DL_test :", X_DL_test.shape)
print("y_DL_test :", y_DL_test.shape)

# 5. Vérifier les classes

print("\n===== TRAIN =====")

print("Normal :", np.sum(y_DL_train == 0))
print("Abnormal :", np.sum(y_DL_train == 1))


print("\n===== TEST =====")

print("Normal :", np.sum(y_DL_test == 0))
print("Abnormal :", np.sum(y_DL_test == 1))



# 6. Vérifier quelques fichiers
print("\n===== EXEMPLES TRAIN =====")

for file in files_train[:5]:
    print(file)


print("\n===== EXEMPLES TEST =====")

for file in files_test[:5]:
    print(file)