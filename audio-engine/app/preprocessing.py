import librosa
import numpy as np

TARGET_SR = 2000 

def load_and_resample(file_bytes: bytes, target_sr: int = TARGET_SR) -> np.ndarray:
    import io
    audio, orig_sr = librosa.load(io.BytesIO(file_bytes), sr=None)  
    audio_resampled = librosa.resample(audio, orig_sr=orig_sr, target_sr=target_sr)
    return audio_resampled

def normalize(audio: np.ndarray) -> np.ndarray:
    # Normalisation min-max entre -1 et 1
    max_val = np.max(np.abs(audio))
    if max_val == 0:
        return audio
    return audio / max_val

def preprocess_pipeline(file_bytes: bytes) -> np.ndarray:
    audio = load_and_resample(file_bytes)
    audio = normalize(audio)
    return audio