from pathlib import Path
import numpy as np
import librosa

from preprocessing import preprocess_pipeline
TARGET_SR = 2000

N_MFCC = 13
N_FFT = 256
HOP_LENGTH = 128

MAX_FRAMES = 640


LABELS = {
    "normal": 0,
    "abnormal": 1
}


def extract_mfcc_dl(
    audio: np.ndarray,
    sr: int = TARGET_SR,
    n_mfcc: int = N_MFCC,
    n_fft: int = N_FFT,
    hop_length: int = HOP_LENGTH,
    max_frames: int = MAX_FRAMES
) -> np.ndarray:

    mfcc = librosa.feature.mfcc(
        y=audio,
        sr=sr,
        n_mfcc=n_mfcc,
        n_fft=n_fft,
        hop_length=hop_length
    )

    current_frames = mfcc.shape[1]

    if current_frames < max_frames:

        padding = max_frames - current_frames

        mfcc = np.pad(
            mfcc,
            ((0, 0), (0, padding)),
            mode="constant"
        )

    else:

        mfcc = mfcc[:, :max_frames]

    return mfcc


def process_audio_file_dl(file_path: Path) -> np.ndarray:

    with open(file_path, "rb") as f:
        file_bytes = f.read()

    audio = preprocess_pipeline(file_bytes)

    mfcc = extract_mfcc_dl(audio)

    return mfcc


def load_dl_dataset(data_dir: str):

    data_path = Path(data_dir)

    X = []
    y = []
    file_paths = []

    for label_name, label in LABELS.items():

        label_dir = data_path / label_name

        if not label_dir.exists():
            print(f"Dossier introuvable : {label_dir}")
            continue

        for file_path in label_dir.rglob("*.wav"):

            try:

                mfcc = process_audio_file_dl(file_path)

                X.append(mfcc)
                y.append(label)
                file_paths.append(str(file_path))

                print(f"OK : {file_path} -> {label_name}")

            except Exception as e:

                print(f"ERREUR : {file_path}")
                print(f"        {e}")

    if not X:
        raise ValueError("Aucun fichier audio valide trouvé.")

    X = np.array(X, dtype=np.float32)
    y = np.array(y, dtype=np.int64)

    return X, y, file_paths


if __name__ == "__main__":

    X_DL, y_DL, files = load_dl_dataset(
        "data/raw/train"
    )

    print("\n==============================")
    print("      DEEP LEARNING DATA")
    print("==============================")

    print("Nombre de fichiers :", len(files))
    print("Shape de X_DL :", X_DL.shape)
    print("Shape de y_DL :", y_DL.shape)

    print("\nNormal :", np.sum(y_DL == 0))
    print("Abnormal :", np.sum(y_DL == 1))