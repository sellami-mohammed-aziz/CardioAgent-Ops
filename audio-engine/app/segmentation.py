import librosa
import numpy as np
from scipy.interpolate import interp1d
from scipy.signal import butter, correlate, find_peaks, sosfiltfilt

SR = 2000
D = 10
ESR = SR // D
MIN_CYCLE_S, MAX_CYCLE_S = 0.4, 1.6
IMG_F, IMG_T = 64, 64
BANDS = [(25, 100), (100, 200), (200, 400)]
N_BINS = 6


def load(path):
    y, sr0 = librosa.load(path, sr=None)
    if sr0 != SR:
        y = librosa.resample(y, orig_sr=sr0, target_sr=SR)
    return y


def bandpass(y, lo=25, hi=400, order=4):
    sos = butter(order, [lo, hi], btype="band", fs=SR, output="sos")
    return sosfiltfilt(sos, y)


def shannon_envelope(y, win_s=0.02):
    x = y / (np.max(np.abs(y)) + 1e-9)
    e = -(x ** 2) * np.log(x ** 2 + 1e-12)
    w = max(1, int(win_s * SR))
    e = np.convolve(e, np.ones(w) / w, mode="same")
    e = (e - e.mean()) / (e.std() + 1e-9)
    n = len(e) // D * D
    return e[:n].reshape(-1, D).mean(axis=1)


def heart_period(env, lo_s=MIN_CYCLE_S, hi_s=MAX_CYCLE_S):
    e = env - env.mean()
    ac = correlate(e, e, mode="full", method="fft")[len(e) - 1:]
    ac = ac / (ac[0] + 1e-9)
    lo, hi = int(lo_s * ESR), int(hi_s * ESR)
    if hi >= len(ac):
        return None, 0.0
    lag = lo + int(np.argmax(ac[lo:hi]))
    return lag / ESR, float(ac[lag])


def build_cycles(peaks, period):
    cycles = []
    for p0, p1 in zip(peaks[:-1], peaks[1:]):
        duration = (p1 - p0) / ESR
        if (
            0.7 * period <= duration <= 1.3 * period
            and MIN_CYCLE_S <= duration <= MAX_CYCLE_S
        ):
            cycles.append((int(p0), int(p1)))
    return cycles


def cycle_features(y, env, sub_peaks, cycle, bands):
    p0, p1 = cycle
    segment = y[p0 * D:p1 * D]
    mfcc = librosa.feature.mfcc(
        y=segment, sr=SR, n_mfcc=13, n_fft=256, hop_length=128, n_mels=40
    )
    envelope_segment = env[p0:p1]
    features = {
        "duration_s": (p1 - p0) / ESR,
        "dom_amp": float(env[p0]),
        "n_subpeaks": int(np.sum((sub_peaks > p0) & (sub_peaks < p1))),
        "env_mean": float(envelope_segment.mean()),
        "env_std": float(envelope_segment.std()),
    }
    for index in range(13):
        features[f"mfcc_mean_{index}"] = float(mfcc[index].mean())
        features[f"mfcc_std_{index}"] = float(mfcc[index].std())
    band_segments = [band[p0 * D:p1 * D] for band in bands]
    band_energy = [float(np.mean(segment ** 2)) + 1e-12 for segment in band_segments]
    for band_index, segment in enumerate(band_segments):
        edges = np.linspace(0, len(segment), N_BINS + 1).astype(int)
        for time_bin in range(N_BINS):
            features[f"band{band_index}_t{time_bin}"] = float(
                np.mean(segment[edges[time_bin]:edges[time_bin + 1]] ** 2)
                / band_energy[band_index]
            )
    for band_index in range(len(bands)):
        features[f"band{band_index}_share"] = (
            band_energy[band_index] / sum(band_energy)
        )
    return features


def cycle_image(y, cycle):
    p0, p1 = cycle
    segment = y[p0 * D:p1 * D]
    spectrogram = np.abs(librosa.stft(segment, n_fft=256, hop_length=16)) ** 2
    spectrogram = spectrogram[:IMG_F]
    decibels = librosa.power_to_db(spectrogram, ref=np.max, top_db=60.0)
    image = np.clip((decibels + 60.0) / 60.0, 0.0, 1.0)
    old_axis = np.linspace(0.0, 1.0, image.shape[1])
    image = interp1d(old_axis, image, axis=1)(np.linspace(0.0, 1.0, IMG_T))
    return (np.clip(image, 0.0, 1.0) * 255).round().astype(np.uint8)


def process_file(row, args):
    y = load(row.path)
    if len(y) < 2 * SR:
        return None
    y = y / (np.max(np.abs(y)) + 1e-9)
    envelope = shannon_envelope(bandpass(y))
    period, confidence = heart_period(envelope)
    result = {
        "y": y,
        "env": envelope,
        "T": period,
        "conf": confidence,
        "dom": np.array([], dtype=int),
        "sub": np.array([], dtype=int),
        "cycles": [],
        "feats": [],
    }
    if period is None or confidence < args.min_periodicity:
        result["status"] = "weak_periodicity"
        return result
    result["dom"], _ = find_peaks(
        envelope,
        distance=max(1, int(0.7 * period * ESR)),
        prominence=args.prominence,
    )
    result["sub"], _ = find_peaks(
        envelope, distance=max(1, int(0.08 * ESR)), prominence=0.5
    )
    result["cycles"] = build_cycles(result["dom"], period)
    bands = [bandpass(y, low, high) for low, high in BANDS]
    result["feats"] = [
        cycle_features(y, envelope, result["sub"], cycle, bands)
        for cycle in result["cycles"]
    ]
    if args.save_images:
        result["imgs"] = [cycle_image(y, cycle) for cycle in result["cycles"]]
    result["status"] = "ok" if result["cycles"] else "no_cycle"
    return result
