"""
Exporte le meilleur modèle PyTorch vers ONNX (cardio_model.onnx)
+ écrit model_config.json (prétraitement associé).

Usage :
    python export_onnx.py --model cnn
    python export_onnx.py --model transformer
    python export_onnx.py --model resnet
    python export_onnx.py --model cnn --checkpoint models/custom_cnn.pth

Sans --checkpoint : exporte des poids aléatoires (test du pipeline).
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from architectures import CustomCNN, TransformerCNN, build_resnet18

BASE_DIR = Path(__file__).resolve().parent.parent   # audio-engine/
MODEL_DIR = BASE_DIR / "models"

MODEL_REGISTRY = {
    "cnn": {
        "builder": CustomCNN,
        "default_checkpoint": "custom_cnn.pth",
        "input_shape": [1, 1, 13, 640],
        "preprocessing": "mfcc_2d",      # (1, 13, 640)
    },
    "transformer": {
        "builder": lambda: TransformerCNN(n_mfcc=13, num_classes=2),
        "default_checkpoint": "transformer_cnn.pth",
        "input_shape": [1, 13, 640],
        "preprocessing": "mfcc_1d",      # (13, 640)
    },
    "resnet": {
        "builder": lambda: build_resnet18(num_classes=2),
        "default_checkpoint": "resnet_transfer.pth",
        "input_shape": [1, 3, 224, 224],
        "preprocessing": "mfcc_resnet",  # resize 224 + 3 canaux
    },
}


class NormalizeWrapper(nn.Module):
    """Bâtie la normalisation (mean/std) dans le graphe ONNX."""

    def __init__(self, model, mean, std):
        super().__init__()
        self.model = model
        self.register_buffer("input_mean", torch.tensor(float(mean)))
        self.register_buffer("input_std", torch.tensor(float(std)))

    def forward(self, x):
        x = (x - self.input_mean) / (self.input_std + 1e-8)
        return self.model(x)


def main():

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model", required=True,
        choices=list(MODEL_REGISTRY.keys()),
    )
    parser.add_argument("--checkpoint", default=None)
    args = parser.parse_args()

    info = MODEL_REGISTRY[args.model]
    ckpt_path = Path(args.checkpoint) if args.checkpoint \
        else MODEL_DIR / info["default_checkpoint"]

    # ---------------- Chargement des poids ----------------

    model = info["builder"]()

    mean, std = 0.0, 1.0

    if ckpt_path.exists():
        ckpt = torch.load(ckpt_path, map_location="cpu")

        model.load_state_dict(ckpt["model_state_dict"])

        # Les 3 scripts n'utilisent pas les mêmes clés
        mean = float(ckpt.get("mean", ckpt.get("train_mean", 0.0)))
        std = float(ckpt.get("std", ckpt.get("train_std", 1.0)))

        print(f"Checkpoint chargé : {ckpt_path}")
        print(f"Normalisation intégrée : mean={mean:.4f}  std={std:.4f}")
    else:
        print(f"ATTENTION : {ckpt_path} introuvable.")
        print("Export avec poids aléatoires (test du pipeline uniquement).")

    model = NormalizeWrapper(model, mean, std)
    model.eval()

    # ---------------- Export ONNX ----------------

    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    onnx_path = MODEL_DIR / "cardio_model.onnx"

    dummy = torch.randn(*info["input_shape"])

    torch.onnx.export(
        model,
        dummy,
        onnx_path,
        input_names=["input"],
        output_names=["output"],
        opset_version=17,
        dynamic_axes={
            "input": {0: "batch"},
            "output": {0: "batch"},
        },
    )

    print(f"\nModèle exporté : {onnx_path}")

    # ---------------- Vérification ONNX vs PyTorch ----------------

    import onnxruntime as ort

    session = ort.InferenceSession(str(onnx_path))
    input_name = session.get_inputs()[0].name

    with torch.no_grad():
        pytorch_out = model(dummy).numpy()

    onnx_out = session.run(None, {input_name: dummy.numpy()})[0]

    diff = np.abs(pytorch_out - onnx_out).max()

    print(f"Vérif ONNX vs PyTorch : écart max = {diff:.2e}")
    assert diff < 1e-5, "Écart trop grand entre ONNX et PyTorch !"

    # ---------------- Config d'inférence ----------------

    config = {
        "model_type": args.model,
        "input_shape": info["input_shape"],
        "preprocessing": info["preprocessing"],
        "classes": {"normal": 0, "abnormal": 1},
        "target_sr": 2000,
        "n_mfcc": 13,
        "n_fft": 256,
        "hop_length": 128,
        "max_frames": 640,
    }

    config_path = MODEL_DIR / "model_config.json"

    with open(config_path, "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)

    print(f"Config écrite  : {config_path}")

    print("\n========================================")
    print("             EXPORT TERMINE")
    print("========================================")


if __name__ == "__main__":
    main()