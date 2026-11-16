"""
Inférence du modèle cardiaque via ONNX Runtime.

    from inference import CardioInference
    engine = CardioInference()
    result = engine.predict_from_bytes(wav_bytes)

Aucune dépendance PyTorch ici : librosa + numpy + onnxruntime suffisent
(c'est ce qui rendra le conteneur final léger).
"""
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort

from preprocessing import preprocess_pipeline
from dl_features import extract_mfcc_dl

BASE_DIR = Path(__file__).resolve().parent.parent   # audio-engine/
MODEL_DIR = BASE_DIR / "models"


def softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - np.max(x))
    return e / e.sum()


class CardioInference:

    def __init__(
        self,
        onnx_path=None,
        config_path=None,
    ):
        onnx_path = onnx_path or (MODEL_DIR / "cardio_model.onnx")
        config_path = config_path or (MODEL_DIR / "model_config.json")

        with open(config_path, "r", encoding="utf-8") as f:
            self.config = json.load(f)

        self.session = ort.InferenceSession(
            str(onnx_path),
            providers=["CPUExecutionProvider"],
        )

        self.input_name = self.session.get_inputs()[0].name

        self.classes = self.config["classes"]   # {"normal": 0, "abnormal": 1}

        print("CardioInference initialisé :")
        print("  ONNX     :", onnx_path)
        print("  Modèle   :", self.config["model_type"])
        print("  Providers:", self.session.get_providers())

    # --------------------------------------------------------
    # PRÉPARATION DE L'ENTRÉE (selon le type de modèle)
    # --------------------------------------------------------

    def _prepare_input(self, mfcc: np.ndarray) -> np.ndarray:
        """mfcc : (13, 640) -> tenseur prêt pour le modèle."""

        prep = self.config["preprocessing"]

        if prep == "mfcc_2d":
            # Custom CNN : (1, 1, 13, 640)
            x = mfcc[np.newaxis, np.newaxis, :, :]

        elif prep == "mfcc_1d":
            # Transformer-CNN : (1, 13, 640)
            x = mfcc[np.newaxis, :, :]

        elif prep == "mfcc_resnet":
            # ResNet : resize 224x224 + 3 canaux -> (1, 3, 224, 224)
            from PIL import Image

            img = Image.fromarray(
                mfcc.astype(np.float32), mode="F"
            ).resize((224, 224), Image.BILINEAR)

            x = np.array(img, dtype=np.float32)
            x = x[np.newaxis, np.newaxis, :, :]
            x = np.repeat(x, 3, axis=1)

        else:
            raise ValueError(
                f"Prétraitement inconnu : {prep}"
            )

        return x.astype(np.float32)

    # --------------------------------------------------------
    # PRÉDICTION DEPUIS DES BYTES WAV
    # --------------------------------------------------------

    def predict_from_bytes(self, wav_bytes: bytes) -> dict:

        # 1. Resampling 2000 Hz + normalisation min-max
        audio = preprocess_pipeline(wav_bytes)

        # 2. MFCC (13, 640) avec padding/truncature
        mfcc = extract_mfcc_dl(audio)

        # 3. Formatage selon le modèle
        x = self._prepare_input(mfcc)

        # 4. Inférence ONNX (la normalisation mean/std
        #    est déjà intégrée dans le graphe)
        logits = self.session.run(
            None, {self.input_name: x}
        )[0][0]

        # 5. Probabilités
        probs = softmax(logits)

        idx_normal = self.classes["normal"]
        idx_abnormal = self.classes["abnormal"]

        prediction = (
            "abnormal"
            if probs[idx_abnormal] >= probs[idx_normal]
            else "normal"
        )

        confidence = float(np.max(probs))

        return {
            "prediction": prediction,
            "confidence": round(confidence, 4),
            "probabilities": {
                "normal": round(float(probs[idx_normal]), 4),
                "abnormal": round(float(probs[idx_abnormal]), 4),
            },
        }


# TEST LOCAL
if __name__ == "__main__":       

    from preprocessing import load_and_resample  

    # Un fichier de chaque classe pour la démo
    test_files = [
        BASE_DIR / "data/raw/train/normal",
        BASE_DIR / "data/raw/train/abnormal",
    ]

    engine = CardioInference()

    print("\n========================================")
    print("       TEST D'INFERENCE ONNX")
    print("========================================")

    import glob

    for folder in test_files:

        wav = sorted(glob.glob(str(folder / "**/*.wav"), recursive=True))[0]

        print(f"\nFichier : {wav}")

        with open(wav, "rb") as f:
            wav_bytes = f.read()

        result = engine.predict_from_bytes(wav_bytes)

        print("Résultat :", result)