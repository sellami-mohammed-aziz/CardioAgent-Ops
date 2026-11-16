from pathlib import Path
import numpy as np

from preprocessing import preprocess_pipeline
from features import extract_features_pipeline


# Correspondance entre les dossiers et les labels
LABELS = {
    "normal": 0,
    "abnormal": 1
}


def load_audio_file(file_path: Path) -> bytes:
    """
    Lit un fichier audio et retourne son contenu sous forme de bytes.
    """
    with open(file_path, "rb") as f:
        return f.read()


def process_audio_file(file_path: Path) -> np.ndarray:
    """
    Charge un fichier audio,
    applique le prétraitement,
    puis extrait les features MFCC.
    """

    # 1. Lire le fichier audio
    file_bytes = load_audio_file(file_path)

    # 2. Resampling à 2000 Hz + normalisation
    audio = preprocess_pipeline(file_bytes)

    # 3. Extraction des MFCC
    features = extract_features_pipeline(audio)

    return features


def load_dataset(data_dir: str):
    """
    Parcourt les dossiers normal et abnormal,
    traite tous les fichiers .wav
    et retourne X, y et les chemins des fichiers.
    """

    data_path = Path(data_dir)

    X = []
    y = []
    file_paths = []

    # Parcourir normal et abnormal
    for label_name, label in LABELS.items():

        label_dir = data_path / label_name

        if not label_dir.exists():
            print(f"Dossier introuvable : {label_dir}")
            continue

        # Chercher tous les fichiers WAV
        for file_path in label_dir.rglob("*.wav"):

            try:
                # Prétraitement + extraction des features
                features = process_audio_file(file_path)

                # Ajouter les données
                X.append(features)
                y.append(label)
                file_paths.append(str(file_path))

                print(f"OK : {file_path} -> {label_name}")

            except Exception as e:
                print(f"ERREUR : {file_path}")
                print(f"        {e}")


    if not X:
        raise ValueError("Aucun fichier audio valide trouvé.")

    # Convertir en NumPy
    X = np.array(X)
    y = np.array(y)

    return X, y, file_paths


if __name__ == "__main__":

    # Chemin vers notre dataset
    X, y, files = load_dataset("data/raw/train")

    print("\n==============================")
    print("       DATASET SUMMARY")
    print("==============================")

    print("Nombre total de fichiers :", len(files))
    print("Shape de X :", X.shape)
    print("Shape de y :", y.shape)

    print("\nNombre de fichiers normal :", np.sum(y == 0))
    print("Nombre de fichiers abnormal :", np.sum(y == 1))