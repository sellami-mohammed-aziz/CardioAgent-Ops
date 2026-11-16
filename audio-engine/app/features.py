import librosa
import numpy as np

def extract_mfcc(audio: np.ndarray, sr: int = 2000, n_mfcc: int = 13) -> np.ndarray:
    mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=n_mfcc)
    mfcc_mean = np.mean(mfcc, axis=1)
    mfcc_std = np.std(mfcc, axis=1)
    return np.concatenate([mfcc_mean, mfcc_std]) 

def extract_features_pipeline(audio: np.ndarray) -> np.ndarray:
    features = extract_mfcc(audio)
    return features