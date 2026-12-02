"""Inference service for the final PCG model bundle."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import joblib
import librosa
import numpy as np
import torch
import torch.nn.functional as F
import xgboost as xgb

from . import segmentation
from .audio_contract import AudioEngineResult
from .resnet_model import ResNet18Img

DEFAULT_BUNDLE_DIR = Path(__file__).resolve().parents[1] / "final_bundle"


OPERATING_POINTS = {
    "youden": "youden",
    "sens_ge_080": "sens>=0.80",
    "sens_ge_085": "sens>=0.85",
    "sens_ge_090": "sens>=0.90",
}
REQUIRED_FILES = (
    "xgb_cycles_all.json",
    "svm_agg.joblib",
    "resnet18.pt",
    "mfcc26_fallback.json",
    "reference_scores.json",
    "bundle_meta.json",
)


def _load_bundle(bundle_dir: str | Path) -> tuple[Path, dict[str, Any], dict[str, np.ndarray]]:
    root = Path(bundle_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"Bundle introuvable : {root}")
    missing = [name for name in REQUIRED_FILES if not (root / name).is_file()]
    if missing:
        raise FileNotFoundError(f"Fichiers manquants dans le bundle : {', '.join(missing)}")
    try:
        meta = _read_json(root / "bundle_meta.json")
        raw_reference = _read_json(root / "reference_scores.json")
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Bundle JSON invalide : {exc}") from exc

    members = meta.get("ensemble_members")
    feature_columns = meta.get("cycle_feature_columns")
    if not isinstance(members, list) or not members:
        raise ValueError("bundle_meta.json: ensemble_members est manquant ou vide")
    if not isinstance(feature_columns, list) or len(feature_columns) != 52:
        raise ValueError("bundle_meta.json: cycle_feature_columns doit contenir exactement 52 colonnes")
    if len(set(feature_columns)) != len(feature_columns):
        raise ValueError("bundle_meta.json: cycle_feature_columns contient des doublons")

    reference: dict[str, np.ndarray] = {}
    for member in [*members, "mfcc26_fallback"]:
        values = raw_reference.get(member)
        if not isinstance(values, list) or not values:
            raise ValueError(f"reference_scores.json: distribution absente pour {member}")
        array = np.asarray(values, dtype=float)
        if np.any(~np.isfinite(array)) or np.any(array[1:] < array[:-1]):
            raise ValueError(f"reference_scores.json: distribution non triée pour {member}")
        reference[member] = array

    resnet_meta = meta.get("resnet")
    if not isinstance(resnet_meta, dict) or not isinstance(resnet_meta.get("resnet_size"), int):
        raise ValueError("bundle_meta.json: configuration resnet.resnet_size absente")
    return root, meta, reference


def _read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except UnicodeDecodeError:
        # Certains bundles historiques ont été écrits en encodage Windows-1252.
        return json.loads(path.read_text(encoding="cp1252"))


def _percentile(reference: np.ndarray, score: float) -> float:
    """Same left/right averaged rank as train_final.percentile."""
    left = np.searchsorted(reference, score, side="left")
    right = np.searchsorted(reference, score, side="right")
    return float((left + right) / (2.0 * len(reference)))


def _positive_probability(model: Any, values: np.ndarray) -> float:
    probabilities = np.asarray(model.predict_proba(values))
    classes = np.asarray(model.classes_)
    positive = np.flatnonzero(classes == 1)
    if len(positive) != 1:
        raise ValueError("Le modèle ne contient pas exactement une classe positive (1)")
    return float(np.mean(probabilities[:, positive[0]]))


def _mfcc26(audio: np.ndarray) -> np.ndarray:
    mfcc = librosa.feature.mfcc(
        y=audio, sr=segmentation.SR, n_mfcc=13, n_fft=256, hop_length=128, n_mels=40
    )
    return np.concatenate([mfcc.mean(axis=1), mfcc.std(axis=1)]).reshape(1, -1)


def _operating_threshold(meta: dict[str, Any], operating_point: str) -> float:
    if operating_point not in OPERATING_POINTS:
        choices = ", ".join(OPERATING_POINTS)
        raise ValueError(f"Point de fonctionnement invalide : {operating_point}. Choix : {choices}")
    wanted = OPERATING_POINTS[operating_point]
    for point in meta.get("operating_points", []):
        if point.get("name") == wanted:
            return float(point["threshold"])
    raise ValueError(f"Point de fonctionnement absent du bundle : {wanted}")


def _contract_result(
    *,
    label: int,
    ensemble_score: float,
    threshold: float,
    operating_point: str,
    fallback_used: bool,
    n_cycles: int,
    member_scores: dict[str, float],
    member_percentiles: dict[str, float],
    mfcc26_fallback_score: float,
) -> dict[str, Any]:
    result = AudioEngineResult.model_validate(
        {
            "schema_version": "1.0.0",
            "label": label,
            "predicted_class": "abnormal" if label == 1 else "normal",
            "score": {
                "value": ensemble_score,
                "kind": (
                    "mfcc26_reference_percentile"
                    if fallback_used
                    else "mean_member_reference_percentiles"
                ),
                "threshold": threshold,
                "operating_point": operating_point,
                "threshold_basis": "observed_current_behavior_not_clinically_calibrated",
            },
            "fallback_used": fallback_used,
            "n_cycles": n_cycles,
            "member_scores": member_scores,
            "member_percentiles": member_percentiles,
            "mfcc26_fallback_score": mfcc26_fallback_score,
            "extensions": {},
        }
    )
    return result.model_dump(mode="json")


def _load_audio(audio_path: str) -> np.ndarray:
    try:
        audio = segmentation.load(audio_path)
    except (OSError, ValueError, RuntimeError) as exc:
        raise ValueError(f"Fichier audio illisible : {audio_path} ({exc})") from exc
    if len(audio) < 2 * segmentation.SR:
        raise ValueError(
            f"Fichier audio trop court : {audio_path} (minimum 2 secondes à {segmentation.SR} Hz)"
        )
    if not np.all(np.isfinite(audio)):
        raise ValueError(f"Fichier audio invalide (valeurs non finies) : {audio_path}")
    return audio / (np.max(np.abs(audio)) + 1e-9)


def predict_recording(
    audio_path: str,
    bundle_dir: str | Path = DEFAULT_BUNDLE_DIR,
    operating_point: str = "youden",
) -> dict[str, Any]:
    """Predict the class of one PCG recording with the final trained bundle."""
    root, meta, reference = _load_bundle(bundle_dir)
    audio = _load_audio(audio_path)

    xgb_cycles = xgb.XGBClassifier()
    xgb_cycles.load_model(str(root / "xgb_cycles_all.json"))
    if int(getattr(xgb_cycles, "n_features_in_", 52)) != len(meta["cycle_feature_columns"]):
        raise ValueError("Le nombre de features du XGBoost ne correspond pas au bundle")
    svm_agg = joblib.load(root / "svm_agg.joblib")
    fallback = xgb.XGBClassifier()
    fallback.load_model(str(root / "mfcc26_fallback.json"))

    mfcc_score = _positive_probability(fallback, _mfcc26(audio))
    args = SimpleNamespace(
        min_periodicity=float(meta["segmentation"]["min_periodicity"]),
        prominence=float(meta["segmentation"]["prominence"]),
        save_images=True,
    )
    result = segmentation.process_file(SimpleNamespace(path=audio_path), args)
    if result is None:
        raise ValueError(f"Fichier audio trop court pour la segmentation : {audio_path}")

    cycles = result["cycles"]
    if not cycles:
        threshold = _operating_threshold(meta, operating_point)
        score = _percentile(reference["mfcc26_fallback"], mfcc_score)
        return _contract_result(
            label=int(score >= threshold),
            ensemble_score=score,
            threshold=threshold,
            operating_point=operating_point,
            fallback_used=True,
            n_cycles=0,
            member_scores={},
            member_percentiles={},
            mfcc26_fallback_score=mfcc_score,
        )

    columns = list(meta["cycle_feature_columns"])
    cycle_rows = result["feats"]
    if any(set(row) != set(columns) for row in cycle_rows):
        raise ValueError("Les colonnes de features produites par la segmentation ne correspondent pas au bundle")
    cycle_values = np.asarray([[row[column] for column in columns] for row in cycle_rows], dtype=np.float32)
    if cycle_values.shape[1] != 52:
        raise ValueError(f"Nombre de features par cycle inattendu : {cycle_values.shape[1]}")

    xgb_score = _positive_probability(xgb_cycles, cycle_values)
    mean = cycle_values.mean(axis=0)
    std = cycle_values.std(axis=0, ddof=1) if len(cycle_values) > 1 else np.zeros(52)
    aggregate = np.empty((1, 104), dtype=np.float32)
    aggregate[0, 0::2] = mean
    aggregate[0, 1::2] = std
    svm_score = _positive_probability(svm_agg, aggregate)

    resnet_meta = meta["resnet"]
    image_size = int(resnet_meta["resnet_size"])
    images = np.asarray(result.get("imgs", []))
    if images.ndim != 3 or images.shape[1:] != (segmentation.IMG_F, segmentation.IMG_T):
        raise ValueError("Les images de cycles ne sont pas de dimension 64x64")
    model = ResNet18Img(pretrained=False, size=image_size)
    state = torch.load(root / "resnet18.pt", map_location="cpu")
    model.load_state_dict(state)
    model.eval()
    expected_mean, expected_std = float(resnet_meta["img_mean"]), float(resnet_meta["img_std"])
    tensor = torch.from_numpy(images).float().div_(255.0)
    tensor = ((tensor - expected_mean) / expected_std).unsqueeze(1)
    with torch.no_grad():
        resnet_score = float(torch.mean(F.softmax(model(tensor), dim=1)[:, 1]).item())

    member_scores = {
        "xgb_cycles_all": xgb_score,
        "svm_agg": svm_score,
        "resnet18": resnet_score,
    }
    member_percentiles = {
        name: _percentile(reference[name], score) for name, score in member_scores.items()
    }
    score = float(np.mean(list(member_percentiles.values())))
    threshold = _operating_threshold(meta, operating_point)
    return _contract_result(
        label=int(score >= threshold),
        ensemble_score=score,
        threshold=threshold,
        operating_point=operating_point,
        fallback_used=False,
        n_cycles=len(cycles),
        member_scores=member_scores,
        member_percentiles=member_percentiles,
        mfcc26_fallback_score=mfcc_score,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Prédiction PCG avec le bundle final")
    parser.add_argument("--audio", required=True, help="Chemin du fichier audio")
    parser.add_argument("--bundle-dir", default=str(DEFAULT_BUNDLE_DIR))
    parser.add_argument("--operating-point", choices=list(OPERATING_POINTS), default="youden")
    parser.add_argument("--output-json", help="Fichier JSON de sortie")
    args = parser.parse_args()
    result = predict_recording(args.audio, args.bundle_dir, args.operating_point)
    payload = json.dumps(result, indent=2, ensure_ascii=False)
    if args.output_json:
        Path(args.output_json).write_text(payload + "\n", encoding="utf-8")
    else:
        print(payload)


if __name__ == "__main__":
    main()
