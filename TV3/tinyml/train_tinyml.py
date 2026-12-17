import argparse
import csv
import json
import os
import time
from collections import defaultdict

import numpy as np
from scipy.io import wavfile

# ==============================================================================
# TinyML Audio Pipeline Config (Matches Edge Impulse MFE & ESP32-S3 DMA)
# ==============================================================================
TARGET_SR = 16000
WINDOW_SAMPLES = 16000          # 1000 ms
WINDOW_STRIDE = 8000            # 500 ms
CLIP_SAMPLES = 24000            # 1500 ms
FRAME_LEN = 512                 # 32 ms
FRAME_STRIDE = 320              # 20 ms -> 49 frames per 1000ms window
N_FFT_BINS = FRAME_LEN // 2 + 1 # 257
N_MELS = 24
MEL_LOW_HZ = 125.0
MEL_HIGH_HZ = 7800.0
N_FEATURES = 40
AGC_TARGET_RMS = 0.10           # Target RMS (-20 dBFS) for distance/SPL invariance
AGC_MIN_GAIN = 0.25             # -12 dB cap for loud near-field signals
AGC_MAX_GAIN = 20.0             # +26 dB cap for far-field INMP441 signals (70 dB SPL @ 1-2m)
WAVEFORM_SILENCE_RMS = 0.0015   # ~49 int16 RMS (5x above INMP441 self-noise; never blocks 3.1kHz alarms)
CLASSES = ["smoke_alarm", "gas_hissing", "normal"]

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_ROOT = os.path.join(BASE_DIR, "dataset_tinyml")
CLEAN_DIR = os.path.join(DATASET_ROOT, "clean_dataset")
META_CSV_PATH = os.path.join(DATASET_ROOT, "dataset_metadata.csv")
FIRMWARE_INCLUDE_DIR = os.path.normpath(os.path.join(BASE_DIR, "..", "firmware", "include"))
MODEL_HEADER_PATH = os.path.join(FIRMWARE_INCLUDE_DIR, "yolo_uno_audio_model.h")
REPORT_JSON_PATH = os.path.join(DATASET_ROOT, "evaluation_report.json")


def hz_to_mel(hz: float) -> float:
    return 2595.0 * np.log10(1.0 + hz / 700.0)


def mel_to_hz(mel: float) -> float:
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)


def build_mel_filterbank() -> np.ndarray:
    """Build 32 triangular Mel filterbank weights over 257 FFT bins (0..8000 Hz)."""
    mel_points = np.linspace(hz_to_mel(MEL_LOW_HZ), hz_to_mel(MEL_HIGH_HZ), N_MELS + 2)
    hz_points = mel_to_hz(mel_points)
    fft_freqs = np.arange(N_FFT_BINS, dtype=np.float32) * (TARGET_SR / float(FRAME_LEN))
    fb = np.zeros((N_MELS, N_FFT_BINS), dtype=np.float32)
    for m in range(N_MELS):
        f_left, f_center, f_right = hz_points[m], hz_points[m + 1], hz_points[m + 2]
        for k in range(N_FFT_BINS):
            fk = fft_freqs[k]
            if f_left < fk <= f_center:
                fb[m, k] = (fk - f_left) / (f_center - f_left)
            elif f_center < fk < f_right:
                fb[m, k] = (f_right - fk) / (f_right - f_center)
    return fb


HANN_WINDOW = (0.5 * (1.0 - np.cos(2.0 * np.pi * np.arange(FRAME_LEN) / (FRAME_LEN - 1)))).astype(np.float32)
MEL_FB = build_mel_filterbank()


def extract_mfe_features_window(pcm_window: np.ndarray) -> np.ndarray:
    """Extract 40-D Soft-AGC distance-invariant DSP features (24 Mel shape + 16 spectral/temporal stats)."""
    raw_rms = float(np.sqrt(np.mean(pcm_window ** 2)))
    agc_gain = AGC_TARGET_RMS / (raw_rms + 1e-6)
    agc_gain = float(np.clip(agc_gain, AGC_MIN_GAIN, AGC_MAX_GAIN))
    norm_win = np.clip(pcm_window * agc_gain, -1.0, 1.0).astype(np.float32)

    n_frames = (WINDOW_SAMPLES - FRAME_LEN) // FRAME_STRIDE + 1  # 49
    frames = np.lib.stride_tricks.sliding_window_view(norm_win, FRAME_LEN)[::FRAME_STRIDE][:n_frames]
    windowed = frames * HANN_WINDOW[None, :]
    spec = np.fft.rfft(windowed, n=FRAME_LEN, axis=1)
    power = (spec.real ** 2 + spec.imag ** 2) / float(FRAME_LEN)  # (49, 257)
    mel_energy = power @ MEL_FB.T                                  # (49, 24)
    log_mel = np.log10(mel_energy + 1e-6).astype(np.float32)       # (49, 24)

    band_mean = np.mean(log_mel, axis=0)                           # 24 dims
    all_mean = float(np.mean(band_mean))
    band_shape = (band_mean - all_mean).astype(np.float32)         # 0..23: loudness-invariant spectral shape

    # 24..27: Temporal standard deviation across 4 frequency sub-bands (6 Mel bands each)
    group_stds = np.zeros(4, dtype=np.float32)
    for g in range(4):
        g_series = np.mean(log_mel[:, g * 6 : (g + 1) * 6], axis=1)
        group_stds[g] = float(np.std(g_series))

    # Spectral morphology & flatness features (28..33)
    high_to_low = float(np.mean(band_mean[16:24]) - np.mean(band_mean[0:8]))
    mid_to_low = float(np.mean(band_mean[8:16]) - np.mean(band_mean[0:8]))

    high_lin = 10.0 ** band_mean[12:24]
    spectral_flatness_high = (10.0 ** float(np.mean(band_mean[12:24]))) / (float(np.mean(high_lin)) + 1e-9)

    full_lin = 10.0 ** band_mean
    spectral_flatness_full = (10.0 ** all_mean) / (float(np.mean(full_lin)) + 1e-9)

    peak_prominence = float(np.max(band_mean) - all_mean)

    # Temporal envelope, flux & waveform features (34..39)
    frame_e = np.mean(log_mel, axis=1)
    temporal_modulation = float(np.mean(np.abs(np.diff(frame_e))))
    frame_e_std = float(np.std(frame_e))
    frame_e_crest = float(np.max(frame_e) - np.mean(frame_e))

    mel_diffs = np.diff(log_mel, axis=0)
    spectral_flux = float(np.mean(np.sqrt(np.mean(mel_diffs ** 2, axis=1))))

    signs = norm_win >= 0.0
    zcr = float(np.mean(signs[1:] != signs[:-1]))
    peak_abs = float(np.max(np.abs(norm_win)))
    rms_val = float(np.sqrt(np.mean(norm_win ** 2)))
    time_crest_log = float(np.log10(peak_abs / (rms_val + 1e-6) + 1e-6))

    extra = np.array(
        [
            all_mean,
            high_to_low,
            mid_to_low,
            spectral_flatness_high,
            spectral_flatness_full,
            peak_prominence,
            temporal_modulation,
            frame_e_std,
            frame_e_crest,
            spectral_flux,
            zcr,
            time_crest_log,
        ],
        dtype=np.float32,
    )
    return np.concatenate([band_shape, group_stds, extra]).astype(np.float32)


def load_metadata_map():
    """Load clip_id -> metadata dict from dataset_metadata.csv."""
    meta = {}
    if os.path.exists(META_CSV_PATH):
        with open(META_CSV_PATH, "r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                meta[row["clip_id"]] = row
    return meta


def _is_kitchen_hard_neg(cls_name: str, meta_row: dict) -> bool:
    if cls_name != "normal":
        return False
    src = meta_row.get("source_dataset", "")
    lbl = str(meta_row.get("labels", "")).lower()
    if src.startswith("FSD50K") or src.startswith("Wikimedia") or src in (
        "INMP441-QuietFloor",
        "INMP441-AmbientBroadband",
        "INMP441-LoudClippedRoom",
    ):
        return True
    if lbl in ("12", "15", "17", "35", "36", "quiet_floor", "loud_clipped_room"):
        return True
    return any(
        k in lbl
        for k in (
            "fry", "boil", "water", "dish", "fan", "sink", "kitchen", "cutlery", "air_cond",
            "loud_", "chatter", "crowd", "shout", "scream", "laugh", "applause", "clap",
            "music", "sing", "traffic", "chime", "bell", "telephone",
        )
    )


def load_split_dataset(split_name: str, meta_map: dict):
    """Load 1.5s clean WAV clips and extract two 1000ms windows per clip."""
    win_X, win_y, win_hard_neg = [], [], []
    clip_windows, clip_labels, clip_paths, clip_groups = [], [], [], []
    for cls_idx, cls_name in enumerate(CLASSES):
        cls_dir = os.path.join(CLEAN_DIR, split_name, cls_name)
        if not os.path.isdir(cls_dir):
            continue
        for fname in sorted(os.listdir(cls_dir)):
            if not fname.endswith(".wav"):
                continue
            fpath = os.path.join(cls_dir, fname)
            sr, data = wavfile.read(fpath)
            if sr != TARGET_SR:
                continue
            audio = data.astype(np.float32) / 32768.0
            if len(audio) < CLIP_SAMPLES:
                audio = np.pad(audio, (0, CLIP_SAMPLES - len(audio)))
            w0 = extract_mfe_features_window(audio[:WINDOW_SAMPLES])
            w1 = extract_mfe_features_window(audio[WINDOW_STRIDE : WINDOW_STRIDE + WINDOW_SAMPLES])
            m = meta_map.get(fname, {})
            is_hn = _is_kitchen_hard_neg(cls_name, m)
            win_X.extend([w0, w1])
            win_y.extend([cls_idx, cls_idx])
            win_hard_neg.extend([is_hn, is_hn])
            clip_windows.append((w0, w1))
            clip_labels.append(cls_idx)
            clip_paths.append(fpath)
            grp = m.get("source_group") or m.get("original_filename") or fname
            clip_groups.append(f"{cls_name}::{grp}")
    return (
        np.array(win_X, dtype=np.float32),
        np.array(win_y, dtype=np.int64),
        clip_windows,
        np.array(clip_labels, dtype=np.int64),
        clip_paths,
        clip_groups,
        np.array(win_hard_neg, dtype=bool),
    )


def softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exps = np.exp(shifted)
    return exps / np.sum(exps, axis=1, keepdims=True)


def forward_mlp(X: np.ndarray, params: dict):
    z1 = X @ params["W1"] + params["b1"]
    a1 = np.maximum(0.0, z1)
    z2 = a1 @ params["W2"] + params["b2"]
    a2 = np.maximum(0.0, z2)
    logits = a2 @ params["W3"] + params["b3"]
    probs = softmax(logits)
    return probs, (X, z1, a1, z2, a2)


def quantize_mlp_int8(params: dict, X_cal: np.ndarray) -> dict:
    """
    Full-Integer INT8 Post-Training Quantization following the TFLite Micro spec:
      - Weights: Symmetric per-output-channel int8 in [-127, 127], zero_point = 0
      - Input x: Symmetric per-tensor int8 in [-127, 127], zero_point = 0
      - ReLU hidden activations (h1, h2): Asymmetric per-tensor int8 in [-128, 127], zero_point = -128
        (utilizes all 255 positive levels [0..255] for ReLU outputs)
      - Biases & MACs: int32 accumulation with pre-folded zero-point compensation
        B_eff[j] = round(b[j] / (S_in * S_w[j])) - z_in * sum_i W_q[i, j]
    """
    _, (_, _, a1_cal, _, a2_cal) = forward_mlp(X_cal, params)

    s_x = max(float(np.max(np.abs(X_cal))) / 127.0, 1e-6)
    s_a1 = max(float(np.max(a1_cal)) / 255.0, 1e-6)
    s_a2 = max(float(np.max(a2_cal)) / 255.0, 1e-6)

    def quant_weights_per_channel(W: np.ndarray):
        max_abs = np.max(np.abs(W), axis=0)
        scales = np.maximum(max_abs / 127.0, 1e-8).astype(np.float32)
        W_q = np.clip(np.round(W / scales[None, :]), -127, 127).astype(np.int8)
        return W_q, scales

    W1_q, sw1 = quant_weights_per_channel(params["W1"])
    W2_q, sw2 = quant_weights_per_channel(params["W2"])
    W3_q, sw3 = quant_weights_per_channel(params["W3"])

    # Layer 1: z_x = 0 -> no zero-point offset
    b1_q = np.round(params["b1"] / (s_x * sw1)).astype(np.int32)
    m1_req = ((s_x * sw1) / s_a1).astype(np.float32)

    # Layer 2: z_a1 = -128 -> fold -z_a1 * sum_i(W2_q[i, j]) = +128 * sum_i(W2_q[i, j]) into int32 bias
    b2_q = (
        np.round(params["b2"] / (s_a1 * sw2)).astype(np.int64)
        + 128 * np.sum(W2_q.astype(np.int64), axis=0)
    ).astype(np.int32)
    m2_req = ((s_a1 * sw2) / s_a2).astype(np.float32)

    # Layer 3: z_a2 = -128 -> fold +128 * sum_i(W3_q[i, j]) into int32 bias; dequantize logits for Softmax
    b3_q = (
        np.round(params["b3"] / (s_a2 * sw3)).astype(np.int64)
        + 128 * np.sum(W3_q.astype(np.int64), axis=0)
    ).astype(np.int32)
    m3_deq = (s_a2 * sw3).astype(np.float32)

    int8_weights_biases_bytes = int(
        W1_q.size + W2_q.size + W3_q.size + (b1_q.size + b2_q.size + b3_q.size) * 4
    )
    int8_scales_bytes = int((m1_req.size + m2_req.size + m3_deq.size) * 4 + 4)

    return {
        "s_x": np.float32(s_x),
        "inv_s_x": np.float32(1.0 / s_x),
        "s_a1": np.float32(s_a1),
        "s_a2": np.float32(s_a2),
        "W1_q": W1_q,
        "b1_q": b1_q,
        "m1_req": m1_req,
        "W2_q": W2_q,
        "b2_q": b2_q,
        "m2_req": m2_req,
        "W3_q": W3_q,
        "b3_q": b3_q,
        "m3_deq": m3_deq,
        "int8_weights_biases_bytes": int8_weights_biases_bytes,
        "int8_total_bytes": int8_weights_biases_bytes + int8_scales_bytes,
    }


def _round_half_away_from_zero(arr: np.ndarray) -> np.ndarray:
    """Match C99 lroundf() rounding semantics (ties away from zero)."""
    return np.where(arr >= 0.0, np.floor(arr + 0.5), np.ceil(arr - 0.5)).astype(np.int32)


def forward_mlp_int8(X: np.ndarray, qparams: dict) -> np.ndarray:
    """Bit-faithful Python simulation of the C++ INT8xINT8->INT32 MLP inference kernel."""
    x_q = np.clip(_round_half_away_from_zero(X * float(qparams["inv_s_x"])), -127, 127).astype(np.int8)

    acc1 = x_q.astype(np.int32) @ qparams["W1_q"].astype(np.int32) + qparams["b1_q"][None, :]
    h1_pos = np.maximum(acc1, 0)
    h1_q = np.where(
        acc1 <= 0,
        -128,
        np.clip(_round_half_away_from_zero(h1_pos.astype(np.float32) * qparams["m1_req"][None, :]) - 128, -128, 127),
    ).astype(np.int8)

    acc2 = h1_q.astype(np.int32) @ qparams["W2_q"].astype(np.int32) + qparams["b2_q"][None, :]
    h2_pos = np.maximum(acc2, 0)
    h2_q = np.where(
        acc2 <= 0,
        -128,
        np.clip(_round_half_away_from_zero(h2_pos.astype(np.float32) * qparams["m2_req"][None, :]) - 128, -128, 127),
    ).astype(np.int8)

    acc3 = h2_q.astype(np.int32) @ qparams["W3_q"].astype(np.int32) + qparams["b3_q"][None, :]
    logits = acc3.astype(np.float32) * qparams["m3_deq"][None, :]
    return softmax(logits)


def train_mlp(
    X_train: np.ndarray,
    y_train: np.ndarray,
    hidden_dims: tuple = (48, 24),
    seed: int = 42,
    epochs: int = 360,
    lr_init: float = 0.006,
    weight_decay: float = 5.0e-3,
    dropout: float = 0.12,
    label_smoothing: float = 0.03,
    feature_noise_std: float = 0.04,
    class_boost: tuple = (1.0, 1.0, 1.0),
    hard_neg_mask: np.ndarray = None,
    hard_neg_mult: float = 1.5,
):
    """Train a compact 40 -> H1 -> H2 -> 3 MLP with class-balanced smoothed CE, dropout, and Adam."""
    rng = np.random.default_rng(seed)
    h1, h2 = hidden_dims
    n_samples = X_train.shape[0]
    counts = np.bincount(y_train, minlength=len(CLASSES)).astype(np.float32)
    class_weights = np.sum(counts) / (len(CLASSES) * np.maximum(counts, 1.0))
    class_weights = class_weights * np.array(class_boost, dtype=np.float32)
    sample_weights = class_weights[y_train]
    if hard_neg_mask is not None and len(hard_neg_mask) == n_samples:
        sample_weights = np.where(hard_neg_mask, sample_weights * hard_neg_mult, sample_weights)
    sample_weights /= np.mean(sample_weights)

    params = {
        "W1": (rng.standard_normal((N_FEATURES, h1)) * np.sqrt(2.0 / N_FEATURES)).astype(np.float32),
        "b1": np.zeros(h1, dtype=np.float32),
        "W2": (rng.standard_normal((h1, h2)) * np.sqrt(2.0 / h1)).astype(np.float32),
        "b2": np.zeros(h2, dtype=np.float32),
        "W3": (rng.standard_normal((h2, len(CLASSES))) * np.sqrt(2.0 / h2)).astype(np.float32),
        "b3": np.zeros(len(CLASSES), dtype=np.float32),
    }

    m = {k: np.zeros_like(v) for k, v in params.items()}
    v = {k: np.zeros_like(v) for k, v in params.items()}
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    batch_size = min(64, n_samples)

    step = 0
    for epoch in range(epochs):
        lr = lr_init * (0.05 + 0.95 * 0.5 * (1.0 + np.cos(np.pi * epoch / epochs)))
        perm = rng.permutation(n_samples)
        for start in range(0, n_samples, batch_size):
            idx = perm[start : start + batch_size]
            xb, yb, wb = X_train[idx], y_train[idx], sample_weights[idx]
            if feature_noise_std > 0.0:
                xb = xb + (rng.standard_normal(xb.shape).astype(np.float32) * feature_noise_std)

            z1 = xb @ params["W1"] + params["b1"]
            a1 = np.maximum(0.0, z1)
            if dropout > 0.0:
                mask1 = (rng.random(a1.shape) >= dropout).astype(np.float32) / (1.0 - dropout)
                a1_d = a1 * mask1
            else:
                mask1 = None
                a1_d = a1

            z2 = a1_d @ params["W2"] + params["b2"]
            a2 = np.maximum(0.0, z2)
            if dropout > 0.0:
                mask2 = (rng.random(a2.shape) >= dropout).astype(np.float32) / (1.0 - dropout)
                a2_d = a2 * mask2
            else:
                mask2 = None
                a2_d = a2

            logits = a2_d @ params["W3"] + params["b3"]
            probs = softmax(logits)

            one_hot = np.zeros_like(probs)
            one_hot[np.arange(len(yb)), yb] = 1.0
            target = (1.0 - label_smoothing) * one_hot + (label_smoothing / float(len(CLASSES)))
            dlogits = (probs - target) * wb[:, None] / len(yb)

            grads = {}
            grads["W3"] = a2_d.T @ dlogits + weight_decay * params["W3"]
            grads["b3"] = np.sum(dlogits, axis=0)
            da2 = dlogits @ params["W3"].T
            if mask2 is not None:
                da2 = da2 * mask2
            dz2 = da2 * (z2 > 0)
            grads["W2"] = a1_d.T @ dz2 + weight_decay * params["W2"]
            grads["b2"] = np.sum(dz2, axis=0)
            da1 = dz2 @ params["W2"].T
            if mask1 is not None:
                da1 = da1 * mask1
            dz1 = da1 * (z1 > 0)
            grads["W1"] = xb.T @ dz1 + weight_decay * params["W1"]
            grads["b1"] = np.sum(dz1, axis=0)

            step += 1
            for k in params:
                m[k] = beta1 * m[k] + (1.0 - beta1) * grads[k]
                v[k] = beta2 * v[k] + (1.0 - beta2) * (grads[k] ** 2)
                m_hat = m[k] / (1.0 - beta1 ** step)
                v_hat = v[k] / (1.0 - beta2 ** step)
                params[k] -= lr * m_hat / (np.sqrt(v_hat) + eps)

    return params


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray):
    n_cls = len(CLASSES)
    cm = np.zeros((n_cls, n_cls), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[int(t), int(p)] += 1
    acc = float(np.mean(y_true == y_pred))
    per_class = {}
    for i, name in enumerate(CLASSES):
        tp = cm[i, i]
        fp = int(np.sum(cm[:, i]) - tp)
        fn = int(np.sum(cm[i, :]) - tp)
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
        per_class[name] = {
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1_score": round(f1, 4),
            "support": int(np.sum(cm[i, :])),
        }
    normal_idx = CLASSES.index("normal")
    normal_tot = int(np.sum(cm[normal_idx, :]))
    normal_fp = int(cm[normal_idx, 0] + cm[normal_idx, 1])
    normal_fpr = (normal_fp / normal_tot) if normal_tot > 0 else 0.0
    return acc, cm.tolist(), per_class, normal_fpr


def make_group_folds(clip_labels: np.ndarray, clip_groups: list, k_folds: int = 5, seed: int = 42):
    """Build stratified group folds over train clips so source groups never cross folds."""
    rng = np.random.default_rng(seed)
    grp_to_indices = defaultdict(list)
    grp_label = {}
    for idx, (lbl, grp) in enumerate(zip(clip_labels, clip_groups)):
        grp_to_indices[grp].append(idx)
        grp_label[grp] = int(lbl)

    folds = [[] for _ in range(k_folds)]
    for c_idx in range(len(CLASSES)):
        cls_groups = [g for g, lbl in grp_label.items() if lbl == c_idx]
        rng.shuffle(cls_groups)
        for i, g in enumerate(cls_groups):
            folds[i % k_folds].extend(grp_to_indices[g])
    return [np.array(sorted(f), dtype=np.int64) for f in folds]


def run_train_group_cv(X_tr_raw, y_tr, tr_clip_y, tr_groups, cfg: dict, tr_hard_neg: np.ndarray = None):
    """Evaluate a hyperparameter config via K-fold group CV strictly inside train (never touching test)."""
    folds = make_group_folds(tr_clip_y, tr_groups, k_folds=5, seed=42)
    n_clips = len(tr_clip_y)
    oof_probs = np.zeros((n_clips, len(CLASSES)), dtype=np.float32)

    for fold_idx in range(5):
        val_clip_idx = folds[fold_idx]
        tr_clip_idx = np.concatenate([folds[j] for j in range(5) if j != fold_idx])

        tr_win_idx = np.concatenate([2 * tr_clip_idx, 2 * tr_clip_idx + 1])
        val_win_idx = np.concatenate([2 * val_clip_idx, 2 * val_clip_idx + 1])

        X_f_tr = X_tr_raw[tr_win_idx]
        y_f_tr = y_tr[tr_win_idx]
        hn_f_tr = tr_hard_neg[tr_win_idx] if tr_hard_neg is not None else None
        X_f_val = X_tr_raw[val_win_idx]

        f_mean = np.mean(X_f_tr, axis=0)
        f_std = np.std(X_f_tr, axis=0) + 1e-6
        X_f_tr_n = ((X_f_tr - f_mean) / f_std).astype(np.float32)
        X_f_val_n = ((X_f_val - f_mean) / f_std).astype(np.float32)

        params = train_mlp(
            X_f_tr_n,
            y_f_tr,
            hidden_dims=cfg["hidden_dims"],
            seed=100 + fold_idx,
            epochs=cfg["epochs"],
            lr_init=cfg["lr_init"],
            weight_decay=cfg["weight_decay"],
            dropout=cfg["dropout"],
            label_smoothing=cfg["label_smoothing"],
            feature_noise_std=cfg["feature_noise_std"],
            class_boost=cfg["class_boost"],
            hard_neg_mask=hn_f_tr,
            hard_neg_mult=cfg.get("hard_neg_mult", 1.5),
        )
        val_w_probs, _ = forward_mlp(X_f_val_n, params)
        n_v = len(val_clip_idx)
        val_c_probs = 0.5 * (val_w_probs[:n_v] + val_w_probs[n_v:])
        oof_probs[val_clip_idx] = val_c_probs

    oof_pred = np.argmax(oof_probs, axis=1)
    acc, cm, per_cls, normal_fpr = compute_metrics(tr_clip_y, oof_pred)
    return acc, cm, per_cls, normal_fpr


def export_c_header(
    qparams: dict,
    feat_mean: np.ndarray,
    feat_std: np.ndarray,
    test_acc_fp32: float,
    test_acc_int8: float,
    hidden_dims: tuple,
    confidence_threshold: float = 0.70,
) -> None:
    """Export standalone C/C++ ESP32-S3 header with MFE DSP + Radix-2 FFT + REAL INT8 Quantized MLP + Smoother."""
    h1, h2 = hidden_dims
    param_count = N_FEATURES * h1 + h1 + h1 * h2 + h2 + h2 * len(CLASSES) + len(CLASSES)

    def fmt_f_arr(arr: np.ndarray, per_line: int = 8) -> str:
        flat = arr.flatten()
        lines = []
        for i in range(0, len(flat), per_line):
            chunk = ", ".join(f"{float(x):.7f}f" for x in flat[i : i + per_line])
            lines.append("    " + chunk)
        return ",\n".join(lines)

    def fmt_i_arr(arr: np.ndarray, per_line: int = 16) -> str:
        flat = arr.flatten()
        lines = []
        for i in range(0, len(flat), per_line):
            chunk = ", ".join(f"{int(x):4d}" for x in flat[i : i + per_line])
            lines.append("    " + chunk)
        return ",\n".join(lines)

    def fmt_i32_arr(arr: np.ndarray, per_line: int = 8) -> str:
        flat = arr.flatten()
        lines = []
        for i in range(0, len(flat), per_line):
            chunk = ", ".join(f"{int(x)}" for x in flat[i : i + per_line])
            lines.append("    " + chunk)
        return ",\n".join(lines)

    mel_starts, mel_lens, mel_weights = [], [], []
    for m in range(N_MELS):
        nz = np.where(MEL_FB[m] > 0.0)[0]
        s_bin = int(nz[0])
        e_bin = int(nz[-1]) + 1
        mel_starts.append(s_bin)
        mel_lens.append(e_bin - s_bin)
        mel_weights.extend(MEL_FB[m, s_bin:e_bin].tolist())

    mel_offsets = []
    cur = 0
    for ln in mel_lens:
        mel_offsets.append(cur)
        cur += ln

    int8_bytes = qparams["int8_weights_biases_bytes"]
    int8_total_bytes = qparams["int8_total_bytes"]

    header = f"""#ifndef YOLO_UNO_AUDIO_MODEL_H
#define YOLO_UNO_AUDIO_MODEL_H

#include <stdint.h>
#include <math.h>
#include <stddef.h>

// ============================================================================
// YoloUNO (ESP32-S3) TinyML Audio Model — Smart Dorm Kitchen Safety (T04/T05)
// Features: 16kHz Mono PCM16 -> 1000ms Window / 500ms Stride -> 24-Band MFE + 16 Spectral/Temporal Stats (40-D)
// Model   : REAL INT8 Quantized MLP 40 -> {h1} (ReLU) -> {h2} (ReLU) -> 3 (Softmax)
// Quant   : TFLite Micro spec — Symmetric per-channel int8 weights [-127,127],
//           Asymmetric int8 ReLU activations [-128,127] (zp=-128), int32 MACs & biases
// Labels  : 0 = smoke_alarm, 1 = gas_hissing, 2 = normal
// Test Acc: INT8={test_acc_int8 * 100.0:.2f}% vs FP32={test_acc_fp32 * 100.0:.2f}% (held-out ESC-50 + FSD50K + FSDD)
// ============================================================================

#define YOLO_AUDIO_SR              16000
#define YOLO_AUDIO_WINDOW_SAMPLES  16000
#define YOLO_AUDIO_STRIDE_SAMPLES  8000
#define YOLO_AUDIO_CLIP_SAMPLES    24000
#define YOLO_MFE_FRAME_LEN         512
#define YOLO_MFE_FRAME_STRIDE      320
#define YOLO_MFE_NUM_FRAMES        49
#define YOLO_MFE_NUM_BINS          257
#define YOLO_MFE_NUM_MELS          24
#define YOLO_NUM_FEATURES          40
#define YOLO_MLP_HIDDEN1           {h1}
#define YOLO_MLP_HIDDEN2           {h2}
#define YOLO_NUM_CLASSES           3
#define YOLO_AUDIO_QUANTIZED_INT8  1
#define YOLO_AGC_TARGET_RMS        0.10f
#define YOLO_AGC_MIN_GAIN          0.25f
#define YOLO_AGC_MAX_GAIN          20.0f
#define YOLO_WAVEFORM_SILENCE_RMS  0.0015f
#define YOLO_RMS_SILENCE_GATE      110.0f
#define YOLO_SMOKE_RMS_GATE        250.0f
#define YOLO_SMOKE_CONF_THRESHOLD  0.82f
#define YOLO_SMOKE_RAW_MIN_CONF    0.75f
#define YOLO_SMOKE_STREAK_REQ      3
#define YOLO_SMOKE_TONAL_FRAME_SNR 30.0f
#define YOLO_SMOKE_TONAL_TOP10_SNR 40.0f
#define YOLO_SMOKE_TONAL_MIN_FRM   8
#define YOLO_SMOKE_TONAL_MIN_PAIR  5
#define YOLO_GAS_CONF_THRESHOLD    0.65f
#define YOLO_CONFIDENCE_THRESHOLD  {confidence_threshold:.2f}f

static const char* YOLO_AUDIO_LABELS[YOLO_NUM_CLASSES] = {{
    "smoke_alarm",
    "gas_hissing",
    "normal"
}};

static const float YOLO_HANN_WINDOW[YOLO_MFE_FRAME_LEN] = {{
{fmt_f_arr(HANN_WINDOW)}
}};

static const uint16_t YOLO_MEL_START_BIN[YOLO_MFE_NUM_MELS] = {{
    {", ".join(str(x) for x in mel_starts)}
}};

static const uint16_t YOLO_MEL_LEN[YOLO_MFE_NUM_MELS] = {{
    {", ".join(str(x) for x in mel_lens)}
}};

static const uint16_t YOLO_MEL_OFFSET[YOLO_MFE_NUM_MELS] = {{
    {", ".join(str(x) for x in mel_offsets)}
}};

static const float YOLO_MEL_WEIGHTS[{len(mel_weights)}] = {{
{fmt_f_arr(np.array(mel_weights, dtype=np.float32))}
}};

static const float YOLO_FEAT_MEAN[YOLO_NUM_FEATURES] = {{
{fmt_f_arr(feat_mean)}
}};

static const float YOLO_FEAT_STD[YOLO_NUM_FEATURES] = {{
{fmt_f_arr(feat_std)}
}};

// Full-Integer INT8 Quantization Parameters (TFLite Micro Per-Channel Spec)
#define YOLO_MODEL_PARAM_COUNT      {param_count}
#define YOLO_MODEL_INT8_BYTES       {int8_bytes}
#define YOLO_MODEL_INT8_TOTAL_BYTES {int8_total_bytes}
#define YOLO_INPUT_INV_SCALE        {float(qparams["inv_s_x"]):.7f}f

static const int8_t YOLO_W1_Q[40 * {h1}] = {{
{fmt_i_arr(qparams["W1_q"])}
}};
static const int32_t YOLO_B1_Q[{h1}] = {{
{fmt_i32_arr(qparams["b1_q"])}
}};
static const float YOLO_M1_REQ[{h1}] = {{
{fmt_f_arr(qparams["m1_req"])}
}};

static const int8_t YOLO_W2_Q[{h1} * {h2}] = {{
{fmt_i_arr(qparams["W2_q"])}
}};
static const int32_t YOLO_B2_Q[{h2}] = {{
{fmt_i32_arr(qparams["b2_q"])}
}};
static const float YOLO_M2_REQ[{h2}] = {{
{fmt_f_arr(qparams["m2_req"])}
}};

static const int8_t YOLO_W3_Q[{h2} * 3] = {{
{fmt_i_arr(qparams["W3_q"])}
}};
static const int32_t YOLO_B3_Q[3] = {{
{fmt_i32_arr(qparams["b3_q"])}
}};
static const float YOLO_M3_DEQ[3] = {{
{fmt_f_arr(qparams["m3_deq"])}
}};

// In-place 512-point Radix-2 Cooley-Tukey Complex FFT
static inline void yolo_fft_512(float* real, float* imag) {{
    const int N = 512;
    int j = 0;
    for (int i = 1; i < N; ++i) {{
        int bit = N >> 1;
        while (j & bit) {{
            j ^= bit;
            bit >>= 1;
        }}
        j ^= bit;
        if (i < j) {{
            float tr = real[i]; real[i] = real[j]; real[j] = tr;
            float ti = imag[i]; imag[i] = imag[j]; imag[j] = ti;
        }}
    }}
    const float PI_F = 3.14159265358979323846f;
    for (int len = 2; len <= N; len <<= 1) {{
        float ang = -2.0f * PI_F / (float)len;
        float wlen_r = cosf(ang);
        float wlen_i = sinf(ang);
        int half = len >> 1;
        for (int i = 0; i < N; i += len) {{
            float wr = 1.0f;
            float wi = 0.0f;
            for (int k = 0; k < half; ++k) {{
                int u = i + k;
                int v = u + half;
                float vr = real[v] * wr - imag[v] * wi;
                float vi = real[v] * wi + imag[v] * wr;
                real[v] = real[u] - vr;
                imag[v] = imag[u] - vi;
                real[u] += vr;
                imag[u] += vi;
                float nxt_r = wr * wlen_r - wi * wlen_i;
                wi = wr * wlen_i + wi * wlen_r;
                wr = nxt_r;
            }}
        }}
    }}
}}

// Extract 40-D Soft-AGC MFE features from 16,000 int16 PCM samples (1000 ms @ 16 kHz)
// Returns true raw waveform RMS in [0..1] for accurate silence gating without suppressing tonal alarms.
// If smoke_tonal_ok_out != NULL, evaluates narrowband tonal SNR + frequency continuity in 500..6500 Hz
// directly from the already-computed 512-pt FFT to reject non-tonal loud-room smoke_alarm false positives.
static inline float yolo_extract_mfe_40_ex(
    const int16_t* pcm_16000,
    float features_out[YOLO_NUM_FEATURES],
    bool* smoke_tonal_ok_out
) {{
    static float log_mel[YOLO_MFE_NUM_FRAMES][YOLO_MFE_NUM_MELS];
    static float fft_r[YOLO_MFE_FRAME_LEN];
    static float fft_i[YOLO_MFE_FRAME_LEN];
    static float power[YOLO_MFE_NUM_BINS];

    // 1) Measure raw waveform RMS & compute capped Soft-AGC gain for distance invariance (0.2m..2.0m)
    float raw_sum_sq = 0.0f;
    for (int i = 0; i < YOLO_AUDIO_WINDOW_SAMPLES; ++i) {{
        float v = (float)pcm_16000[i] / 32768.0f;
        raw_sum_sq += v * v;
    }}
    float raw_rms = sqrtf(raw_sum_sq / (float)YOLO_AUDIO_WINDOW_SAMPLES);
    float agc_gain = YOLO_AGC_TARGET_RMS / (raw_rms + 1e-6f);
    if (agc_gain < YOLO_AGC_MIN_GAIN) agc_gain = YOLO_AGC_MIN_GAIN;
    if (agc_gain > YOLO_AGC_MAX_GAIN) agc_gain = YOLO_AGC_MAX_GAIN;

    // Narrowband tonal alarm tracker over 500..6500 Hz (FFT bins 16..208, 193 bins)
    float top10_snr[10] = {{0.0f}};
    int tonal_frames = 0;
    int smooth_pairs = 0;
    bool prev_tonal = false;
    int prev_peak_bin = -100;

    for (int t = 0; t < YOLO_MFE_NUM_FRAMES; ++t) {{
        int start = t * YOLO_MFE_FRAME_STRIDE;
        for (int n = 0; n < YOLO_MFE_FRAME_LEN; ++n) {{
            float v = ((float)pcm_16000[start + n] / 32768.0f) * agc_gain;
            if (v > 1.0f) v = 1.0f;
            if (v < -1.0f) v = -1.0f;
            fft_r[n] = v * YOLO_HANN_WINDOW[n];
            fft_i[n] = 0.0f;
        }}
        yolo_fft_512(fft_r, fft_i);
        for (int k = 0; k < YOLO_MFE_NUM_BINS; ++k) {{
            power[k] = (fft_r[k] * fft_r[k] + fft_i[k] * fft_i[k]) / (float)YOLO_MFE_FRAME_LEN;
        }}

        if (smoke_tonal_ok_out != NULL) {{
            const int B_LO = 16;   // 500 Hz
            const int B_HI = 208;  // 6500 Hz (inclusive -> 193 bins)
            float band_sum = 1e-12f;
            int peak_k = B_LO;
            float peak_p = -1.0f;
            for (int k = B_LO; k <= B_HI; ++k) {{
                float pk = power[k];
                band_sum += pk;
                if (pk > peak_p) {{
                    peak_p = pk;
                    peak_k = k;
                }}
            }}
            int p_lo = (peak_k - 2 > B_LO) ? (peak_k - 2) : B_LO;
            int p_hi = (peak_k + 2 < B_HI) ? (peak_k + 2) : B_HI;
            float e_peak = 0.0f;
            for (int k = p_lo; k <= p_hi; ++k) {{
                e_peak += power[k];
            }}
            float e_rest = band_sum - e_peak;
            if (e_rest < 1e-12f) e_rest = 1e-12f;
            int rest_bins = (B_HI - B_LO + 1) - (p_hi - p_lo + 1);
            float snr = peak_p / (e_rest / (float)rest_bins);

            int min_idx = 0;
            for (int u = 1; u < 10; ++u) {{
                if (top10_snr[u] < top10_snr[min_idx]) min_idx = u;
            }}
            if (snr > top10_snr[min_idx]) {{
                top10_snr[min_idx] = snr;
            }}

            bool is_tonal = (snr >= YOLO_SMOKE_TONAL_FRAME_SNR);
            if (is_tonal) {{
                tonal_frames++;
                int dk = peak_k - prev_peak_bin;
                if (dk < 0) dk = -dk;
                if (prev_tonal && dk <= 4) {{
                    smooth_pairs++;
                }}
            }}
            prev_tonal = is_tonal;
            prev_peak_bin = peak_k;
        }}

        for (int m = 0; m < YOLO_MFE_NUM_MELS; ++m) {{
            uint16_t sb = YOLO_MEL_START_BIN[m];
            uint16_t ln = YOLO_MEL_LEN[m];
            uint16_t off = YOLO_MEL_OFFSET[m];
            float sum = 0.0f;
            for (uint16_t b = 0; b < ln; ++b) {{
                sum += power[sb + b] * YOLO_MEL_WEIGHTS[off + b];
            }}
            log_mel[t][m] = log10f(sum + 1e-6f);
        }}
    }}

    if (smoke_tonal_ok_out != NULL) {{
        float t10_sum = 0.0f;
        for (int u = 0; u < 10; ++u) t10_sum += top10_snr[u];
        float t10_mean = t10_sum * 0.1f;
        *smoke_tonal_ok_out = (t10_mean >= YOLO_SMOKE_TONAL_TOP10_SNR) &&
                              (tonal_frames >= YOLO_SMOKE_TONAL_MIN_FRM) &&
                              (smooth_pairs >= YOLO_SMOKE_TONAL_MIN_PAIR);
    }}

    float band_mean[YOLO_MFE_NUM_MELS];
    float all_mean = 0.0f;
    float max_band = -1e9f;
    for (int m = 0; m < YOLO_MFE_NUM_MELS; ++m) {{
        float s = 0.0f;
        for (int t = 0; t < YOLO_MFE_NUM_FRAMES; ++t) {{
            s += log_mel[t][m];
        }}
        band_mean[m] = s / (float)YOLO_MFE_NUM_FRAMES;
        all_mean += band_mean[m];
        if (band_mean[m] > max_band) max_band = band_mean[m];
    }}
    all_mean /= (float)YOLO_MFE_NUM_MELS;
    for (int m = 0; m < YOLO_MFE_NUM_MELS; ++m) {{
        features_out[m] = band_mean[m] - all_mean;
    }}

    // 24..27: 4 sub-band temporal standard deviations (6 Mel bands each)
    for (int g = 0; g < 4; ++g) {{
        float g_series[YOLO_MFE_NUM_FRAMES];
        float g_mean = 0.0f;
        for (int t = 0; t < YOLO_MFE_NUM_FRAMES; ++t) {{
            float gs = 0.0f;
            for (int m = g * 6; m < (g + 1) * 6; ++m) gs += log_mel[t][m];
            g_series[t] = gs / 6.0f;
            g_mean += g_series[t];
        }}
        g_mean /= (float)YOLO_MFE_NUM_FRAMES;
        float var = 0.0f;
        for (int t = 0; t < YOLO_MFE_NUM_FRAMES; ++t) {{
            float d = g_series[t] - g_mean;
            var += d * d;
        }}
        features_out[24 + g] = sqrtf(var / (float)YOLO_MFE_NUM_FRAMES);
    }}

    // Feature 28: all_mean
    features_out[28] = all_mean;

    // Feature 29: high_to_low (Bands 16..23 minus Bands 0..7)
    // Feature 30: mid_to_low (Bands 8..15 minus Bands 0..7)
    float low_m = 0.0f, mid_m = 0.0f, high_m = 0.0f;
    for (int m = 0; m < 8; ++m) low_m += band_mean[m];
    for (int m = 8; m < 16; ++m) mid_m += band_mean[m];
    for (int m = 16; m < 24; ++m) high_m += band_mean[m];
    features_out[29] = (high_m / 8.0f) - (low_m / 8.0f);
    features_out[30] = (mid_m / 8.0f) - (low_m / 8.0f);

    // Feature 31: spectral_flatness_high (Bands 12..23)
    float sum_log_hi = 0.0f, sum_lin_hi = 0.0f;
    for (int m = 12; m < 24; ++m) {{
        sum_log_hi += band_mean[m];
        sum_lin_hi += powf(10.0f, band_mean[m]);
    }}
    float geo_hi = powf(10.0f, sum_log_hi / 12.0f);
    float arith_hi = (sum_lin_hi / 12.0f) + 1e-9f;
    features_out[31] = geo_hi / arith_hi;

    // Feature 32: spectral_flatness_full (Bands 0..23)
    float sum_lin_full = 0.0f;
    for (int m = 0; m < 24; ++m) {{
        sum_lin_full += powf(10.0f, band_mean[m]);
    }}
    float geo_full = powf(10.0f, all_mean);
    float arith_full = (sum_lin_full / 24.0f) + 1e-9f;
    features_out[32] = geo_full / arith_full;

    // Feature 33: peak_prominence
    features_out[33] = max_band - all_mean;

    // Features 34..36: temporal_modulation, frame_e_std, frame_e_crest
    float frame_e[YOLO_MFE_NUM_FRAMES];
    float fe_mean = 0.0f;
    float fe_max = -1e9f;
    for (int t = 0; t < YOLO_MFE_NUM_FRAMES; ++t) {{
        float s = 0.0f;
        for (int m = 0; m < YOLO_MFE_NUM_MELS; ++m) s += log_mel[t][m];
        frame_e[t] = s / (float)YOLO_MFE_NUM_MELS;
        fe_mean += frame_e[t];
        if (frame_e[t] > fe_max) fe_max = frame_e[t];
    }}
    fe_mean /= (float)YOLO_MFE_NUM_FRAMES;
    float mod_sum = 0.0f;
    for (int t = 0; t < YOLO_MFE_NUM_FRAMES - 1; ++t) {{
        mod_sum += fabsf(frame_e[t + 1] - frame_e[t]);
    }}
    features_out[34] = mod_sum / (float)(YOLO_MFE_NUM_FRAMES - 1);

    float fe_var = 0.0f;
    for (int t = 0; t < YOLO_MFE_NUM_FRAMES; ++t) {{
        float d = frame_e[t] - fe_mean;
        fe_var += d * d;
    }}
    features_out[35] = sqrtf(fe_var / (float)YOLO_MFE_NUM_FRAMES);
    features_out[36] = fe_max - fe_mean;

    // Feature 37: spectral_flux
    float flux_sum = 0.0f;
    for (int t = 0; t < YOLO_MFE_NUM_FRAMES - 1; ++t) {{
        float sq = 0.0f;
        for (int m = 0; m < YOLO_MFE_NUM_MELS; ++m) {{
            float d = log_mel[t + 1][m] - log_mel[t][m];
            sq += d * d;
        }}
        flux_sum += sqrtf(sq / (float)YOLO_MFE_NUM_MELS);
    }}
    features_out[37] = flux_sum / (float)(YOLO_MFE_NUM_FRAMES - 1);

    // Features 38..39: zcr and time_crest_log over Soft-AGC normalized 16,000 samples
    int zc_cnt = 0;
    float peak_abs = 0.0f;
    float sum_sq = 0.0f;
    int prev_sign = (pcm_16000[0] >= 0) ? 1 : 0;
    for (int i = 0; i < YOLO_AUDIO_WINDOW_SAMPLES; ++i) {{
        float v = ((float)pcm_16000[i] / 32768.0f) * agc_gain;
        if (v > 1.0f) v = 1.0f;
        if (v < -1.0f) v = -1.0f;
        float av = fabsf(v);
        if (av > peak_abs) peak_abs = av;
        sum_sq += v * v;
        if (i > 0) {{
            int cur_sign = (v >= 0.0f) ? 1 : 0;
            if (cur_sign != prev_sign) zc_cnt++;
            prev_sign = cur_sign;
        }}
    }}
    features_out[38] = (float)zc_cnt / (float)(YOLO_AUDIO_WINDOW_SAMPLES - 1);
    float rms_val = sqrtf(sum_sq / (float)YOLO_AUDIO_WINDOW_SAMPLES);
    features_out[39] = log10f(peak_abs / (rms_val + 1e-6f) + 1e-6f);
    return raw_rms;
}}

static inline float yolo_extract_mfe_40(const int16_t* pcm_16000, float features_out[YOLO_NUM_FEATURES]) {{
    return yolo_extract_mfe_40_ex(pcm_16000, features_out, NULL);
}}

// Run REAL INT8 Quantized MLP forward pass (int8 x int8 -> int32 MACs) on a 1000ms window
static inline int yolo_audio_infer_window_ex(const int16_t* pcm_16000, float probs_out[YOLO_NUM_CLASSES], bool* is_active_out) {{
    float x[YOLO_NUM_FEATURES];
    bool smoke_tonal_ok = false;
    float raw_rms = yolo_extract_mfe_40_ex(pcm_16000, x, &smoke_tonal_ok);
    bool is_active = (raw_rms >= YOLO_WAVEFORM_SILENCE_RMS);
    if (is_active_out != NULL) {{
        *is_active_out = is_active;
    }}

    // True waveform-RMS silence guard (~49 int16): blocks pure silence/self-noise without ever
    // suppressing loud narrowband piezo smoke alarms (3.1 kHz) that concentrate energy in 1-2 Mel bands.
    if (!is_active) {{
        probs_out[0] = 0.0f;
        probs_out[1] = 0.0f;
        probs_out[2] = 1.0f;
        return 2;
    }}

    // Quantize standardized 40-D input features to symmetric int8 [-127, 127] (zp = 0)
    int8_t x_q[YOLO_NUM_FEATURES];
    for (int i = 0; i < YOLO_NUM_FEATURES; ++i) {{
        float xn = (x[i] - YOLO_FEAT_MEAN[i]) / YOLO_FEAT_STD[i];
        int32_t q = (int32_t)lroundf(xn * YOLO_INPUT_INV_SCALE);
        if (q > 127) q = 127;
        if (q < -127) q = -127;
        x_q[i] = (int8_t)q;
    }}

    // Layer 1: int8 x int8 -> int32 MAC + fused ReLU -> asymmetric int8 [-128, 127] (zp = -128)
    int8_t h1_q[YOLO_MLP_HIDDEN1];
    for (int j = 0; j < YOLO_MLP_HIDDEN1; ++j) {{
        int32_t acc = YOLO_B1_Q[j];
        for (int i = 0; i < YOLO_NUM_FEATURES; ++i) {{
            acc += (int32_t)x_q[i] * (int32_t)YOLO_W1_Q[i * YOLO_MLP_HIDDEN1 + j];
        }}
        if (acc <= 0) {{
            h1_q[j] = -128;
        }} else {{
            int32_t q = (int32_t)lroundf((float)acc * YOLO_M1_REQ[j]) - 128;
            if (q > 127) q = 127;
            h1_q[j] = (int8_t)q;
        }}
    }}

    // Layer 2: int8 x int8 -> int32 MAC (pre-folded zp=-128 in YOLO_B2_Q) + fused ReLU -> int8 [-128, 127]
    int8_t h2_q[YOLO_MLP_HIDDEN2];
    for (int j = 0; j < YOLO_MLP_HIDDEN2; ++j) {{
        int32_t acc = YOLO_B2_Q[j];
        for (int i = 0; i < YOLO_MLP_HIDDEN1; ++i) {{
            acc += (int32_t)h1_q[i] * (int32_t)YOLO_W2_Q[i * YOLO_MLP_HIDDEN2 + j];
        }}
        if (acc <= 0) {{
            h2_q[j] = -128;
        }} else {{
            int32_t q = (int32_t)lroundf((float)acc * YOLO_M2_REQ[j]) - 128;
            if (q > 127) q = 127;
            h2_q[j] = (int8_t)q;
        }}
    }}

    // Layer 3: int8 x int8 -> int32 MAC (pre-folded zp=-128 in YOLO_B3_Q) -> dequantize logits -> Softmax
    float logits[YOLO_NUM_CLASSES];
    float max_l = -1e9f;
    for (int j = 0; j < YOLO_NUM_CLASSES; ++j) {{
        int32_t acc = YOLO_B3_Q[j];
        for (int i = 0; i < YOLO_MLP_HIDDEN2; ++i) {{
            acc += (int32_t)h2_q[i] * (int32_t)YOLO_W3_Q[i * YOLO_NUM_CLASSES + j];
        }}
        float l = (float)acc * YOLO_M3_DEQ[j];
        logits[j] = l;
        if (l > max_l) max_l = l;
    }}

    float exp_sum = 0.0f;
    for (int j = 0; j < YOLO_NUM_CLASSES; ++j) {{
        probs_out[j] = expf(logits[j] - max_l);
        exp_sum += probs_out[j];
    }}
    for (int j = 0; j < YOLO_NUM_CLASSES; ++j) {{
        probs_out[j] /= exp_sum;
    }}

    // Smoke-alarm-only acoustic tonal guard: non-tonal loud/room/broadband sounds cannot be a smoke alarm.
    // Leaves gas_hissing (probs_out[1]) completely untouched.
    if (!smoke_tonal_ok && probs_out[0] > 0.0f) {{
        float removed = probs_out[0] * 0.85f;
        probs_out[0] -= removed;
        probs_out[2] += removed;
    }}

    int best_idx = 0;
    for (int j = 0; j < YOLO_NUM_CLASSES; ++j) {{
        if (probs_out[j] > probs_out[best_idx]) best_idx = j;
    }}
    return best_idx;
}}

static inline int yolo_audio_infer_window(const int16_t* pcm_16000, float probs_out[YOLO_NUM_CLASSES]) {{
    return yolo_audio_infer_window_ex(pcm_16000, probs_out, NULL);
}}

// Run two overlapping 1000ms windows (0ms & 500ms) on a 1500ms (24,000-sample) clip.
// Uses active-window weighting so silent pauses between intermittent alarm beeps do not dilute detections.
static inline int yolo_audio_infer_clip_1500ms(const int16_t* pcm_24000, float probs_out[YOLO_NUM_CLASSES], float* confidence_out) {{
    float p0[YOLO_NUM_CLASSES], p1[YOLO_NUM_CLASSES];
    bool a0 = false, a1 = false;
    yolo_audio_infer_window_ex(pcm_24000, p0, &a0);
    yolo_audio_infer_window_ex(pcm_24000 + YOLO_AUDIO_STRIDE_SAMPLES, p1, &a1);
    for (int j = 0; j < YOLO_NUM_CLASSES; ++j) {{
        if (a0 && !a1) {{
            probs_out[j] = p0[j];
        }} else if (!a0 && a1) {{
            probs_out[j] = p1[j];
        }} else {{
            probs_out[j] = 0.5f * (p0[j] + p1[j]);
        }}
    }}
    // Smoke-alarm-only dual-window agreement: suppress one-window transient spikes when both windows are active.
    if (a0 && a1) {{
        float lo_smk = (p0[0] < p1[0]) ? p0[0] : p1[0];
        float hi_smk = (p0[0] > p1[0]) ? p0[0] : p1[0];
        if (lo_smk < 0.25f && hi_smk > 0.25f) {{
            float geo = sqrtf((p0[0] * p1[0] > 0.0f) ? (p0[0] * p1[0]) : 0.0f);
            float diff = probs_out[0] - geo;
            if (diff > 0.0f) {{
                probs_out[0] = geo;
                probs_out[2] += diff;
            }}
        }}
    }}
    int best_idx = 0;
    for (int j = 0; j < YOLO_NUM_CLASSES; ++j) {{
        if (probs_out[j] > probs_out[best_idx]) best_idx = j;
    }}
    if (confidence_out != NULL) {{
        *confidence_out = probs_out[best_idx];
    }}
    return best_idx;
}}

// Anti-false-positive temporal smoother with RMS silence gate, per-class streaks, and release hysteresis
typedef struct {{
    float ema_probs[YOLO_NUM_CLASSES];
    int streak_smoke;
    int streak_gas;
    int clear_streak;
    int consecutive_danger;
    int last_stable_class;
    int raw_top_class;
}} YoloAudioSmoother;

static inline void yolo_smoother_init(YoloAudioSmoother* s) {{
    s->ema_probs[0] = 0.0f;
    s->ema_probs[1] = 0.0f;
    s->ema_probs[2] = 1.0f;
    s->streak_smoke = 0;
    s->streak_gas = 0;
    s->clear_streak = 0;
    s->consecutive_danger = 0;
    s->last_stable_class = 2; // normal
    s->raw_top_class = 2;
}}

static inline const char* yolo_smoother_update_ex(
    YoloAudioSmoother* s,
    const float raw_probs[YOLO_NUM_CLASSES],
    float clip_rms,
    float noise_floor_rms
) {{
    float eff_probs[YOLO_NUM_CLASSES] = {{raw_probs[0], raw_probs[1], raw_probs[2]}};
    float gate = YOLO_RMS_SILENCE_GATE;
    if (noise_floor_rms * 1.8f > gate) gate = noise_floor_rms * 1.8f;
    if (gate > 220.0f) gate = 220.0f; // Never block far-field 70 dB SPL gas leaks (~250-450 RMS)
    if (clip_rms >= 0.0f && clip_rms < gate) {{
        eff_probs[0] = 0.0f;
        eff_probs[1] = 0.0f;
        eff_probs[2] = 1.0f;
    }} else if (clip_rms >= 0.0f) {{
        // Smoke-alarm-only loudness margin: leaves far-field gas_hissing untouched.
        float smoke_gate = YOLO_SMOKE_RMS_GATE;
        if (noise_floor_rms * 2.2f > smoke_gate) smoke_gate = noise_floor_rms * 2.2f;
        if (smoke_gate > 420.0f) smoke_gate = 420.0f;
        if (clip_rms < smoke_gate && eff_probs[0] > 0.0f) {{
            eff_probs[2] += eff_probs[0];
            eff_probs[0] = 0.0f;
        }}
    }}

    const float alpha = 0.72f;
    int top_cls = 0;
    for (int j = 0; j < YOLO_NUM_CLASSES; ++j) {{
        s->ema_probs[j] = alpha * eff_probs[j] + (1.0f - alpha) * s->ema_probs[j];
        if (s->ema_probs[j] > s->ema_probs[top_cls]) top_cls = j;
    }}
    s->raw_top_class = top_cls;

    if (top_cls == 0 &&
        eff_probs[0] >= YOLO_SMOKE_RAW_MIN_CONF &&
        s->ema_probs[0] >= YOLO_SMOKE_CONF_THRESHOLD) {{
        s->streak_smoke++;
        s->streak_gas = 0;
        s->clear_streak = 0;
        if (s->streak_smoke >= YOLO_SMOKE_STREAK_REQ) {{
            s->last_stable_class = 0;
        }}
    }} else if (top_cls == 1 && s->ema_probs[1] >= YOLO_GAS_CONF_THRESHOLD) {{
        s->streak_gas++;
        s->streak_smoke = 0;
        s->clear_streak = 0;
        if (s->streak_gas >= 3) {{
            s->last_stable_class = 1;
        }}
    }} else {{
        s->streak_smoke = 0;
        s->streak_gas = 0;
        s->clear_streak++;
        if (s->clear_streak >= 2) {{
            s->last_stable_class = 2;
        }}
    }}
    s->consecutive_danger = (s->streak_smoke > s->streak_gas) ? s->streak_smoke : s->streak_gas;
    return YOLO_AUDIO_LABELS[s->last_stable_class];
}}

static inline const char* yolo_smoother_update(YoloAudioSmoother* s, const float raw_probs[YOLO_NUM_CLASSES]) {{
    return yolo_smoother_update_ex(s, raw_probs, -1.0f, 0.0f);
}}

// Generate deterministic 16kHz 1500ms PCM16 test waveforms for Wokwi Simulator
// class_id: 0 = smoke_alarm (3.1 kHz beep), 1 = gas_hissing (4-7.5 kHz hiss), 2 = normal (dorm fan hum)
static inline void yolo_fill_sim_waveform(int class_id, int16_t* pcm_24000) {{
    uint32_t rng_state = 2463534242u;
    float prev_noise = 0.0f;
    float lp_state = 0.0f;
    const float TWO_PI_F = 6.28318530718f;

    for (int i = 0; i < YOLO_AUDIO_CLIP_SAMPLES; ++i) {{
        rng_state = rng_state * 1664525u + 1013904223u;
        float w = ((float)((int32_t)(rng_state >> 16) - 32768)) / 32768.0f;
        float hp = w - 0.88f * prev_noise;
        prev_noise = w;
        lp_state = 0.92f * lp_state + 0.08f * w;

        float t = (float)i / (float)YOLO_AUDIO_SR;
        float sample = 0.0f;
        if (class_id == 0) {{
            // Smoke alarm: strong 3.1 kHz tonal beep (250ms ON / 150ms OFF)
            int phase_ms = (i * 1000 / YOLO_AUDIO_SR) % 400;
            float env = (phase_ms < 250) ? 0.55f : 0.02f;
            sample = env * sinf(TWO_PI_F * 3100.0f * t) + 0.01f * lp_state;
        }} else if (class_id == 1) {{
            // Gas hissing: steady high-frequency broadband hiss (4 - 7.5 kHz)
            sample = 0.32f * hp + 0.04f * w;
        }} else {{
            // Normal: dorm room quiet background + 110 Hz electric fan hum
            sample = 0.04f * lp_state + 0.025f * sinf(TWO_PI_F * 110.0f * t) + 0.012f * sinf(TWO_PI_F * 220.0f * t);
        }}

        if (sample > 0.98f) sample = 0.98f;
        if (sample < -0.98f) sample = -0.98f;
        pcm_24000[i] = (int16_t)(sample * 32767.0f);
    }}
}}

#endif // YOLO_UNO_AUDIO_MODEL_H
"""
    with open(MODEL_HEADER_PATH, "w", encoding="utf-8") as f:
        f.write(header)


def main():
    parser = argparse.ArgumentParser(description="Train and optimize YoloUNO TinyML Audio MLP")
    parser.add_argument("--h1", type=int, default=48)
    parser.add_argument("--h2", type=int, default=24)
    parser.add_argument("--epochs", type=int, default=320)
    parser.add_argument("--lr", type=float, default=0.006)
    parser.add_argument("--wd", type=float, default=6.0e-3)
    parser.add_argument("--dropout", type=float, default=0.15)
    parser.add_argument("--noise", type=float, default=0.04)
    parser.add_argument("--normal-boost", type=float, default=1.45)
    parser.add_argument("--gas-boost", type=float, default=1.55)
    parser.add_argument("--smoke-boost", type=float, default=1.0)
    parser.add_argument("--hard-neg-mult", type=float, default=1.35)
    parser.add_argument("--skip-cv", action="store_true")
    parser.add_argument("--tune", action="store_true", help="Search optimal regularized config via Train-only 5-fold Group CV")
    args = parser.parse_args()

    t0 = time.time()
    meta_map = load_metadata_map()
    print("[1/4] Loading clean 16kHz Mono dataset & extracting 40-D MFE features...")
    X_tr, y_tr, tr_clips, tr_clip_y, _, tr_groups, tr_hard_neg = load_split_dataset("train", meta_map)
    X_te, y_te, te_clips, te_clip_y, te_paths, _, _ = load_split_dataset("test", meta_map)
    print(f"  Train windows: {len(X_tr)} ({len(tr_clips)} clips, {int(np.sum(tr_hard_neg))} hard-neg wins) | Test windows: {len(X_te)} ({len(te_clips)} clips)")

    if args.tune:
        print("[2/4] Running Train-Only 5-Fold Group CV Hyperparameter Optimization (Test split untouched)...")
        candidates = [
            {"hidden_dims": (48, 24), "epochs": 280, "lr_init": 0.005, "weight_decay": 0.015, "dropout": 0.18, "label_smoothing": 0.03, "feature_noise_std": 0.05, "class_boost": (1.0, 1.35, 1.45), "hard_neg_mult": 1.35},
            {"hidden_dims": (48, 24), "epochs": 280, "lr_init": 0.005, "weight_decay": 0.016, "dropout": 0.18, "label_smoothing": 0.03, "feature_noise_std": 0.05, "class_boost": (1.0, 1.45, 1.50), "hard_neg_mult": 1.40},
            {"hidden_dims": (48, 24), "epochs": 280, "lr_init": 0.005, "weight_decay": 0.018, "dropout": 0.20, "label_smoothing": 0.03, "feature_noise_std": 0.06, "class_boost": (1.0, 1.55, 1.45), "hard_neg_mult": 1.35},
            {"hidden_dims": (48, 24), "epochs": 300, "lr_init": 0.005, "weight_decay": 0.014, "dropout": 0.16, "label_smoothing": 0.03, "feature_noise_std": 0.05, "class_boost": (1.0, 1.65, 1.55), "hard_neg_mult": 1.35},
            {"hidden_dims": (32, 16), "epochs": 280, "lr_init": 0.006, "weight_decay": 0.014, "dropout": 0.16, "label_smoothing": 0.03, "feature_noise_std": 0.05, "class_boost": (1.0, 1.45, 1.50), "hard_neg_mult": 1.35},
            {"hidden_dims": (32, 16), "epochs": 280, "lr_init": 0.006, "weight_decay": 0.016, "dropout": 0.18, "label_smoothing": 0.03, "feature_noise_std": 0.06, "class_boost": (1.0, 1.60, 1.50), "hard_neg_mult": 1.40},
        ]
        best_cv_obj = -1e9
        cfg = candidates[0]
        for idx_c, cand_cfg in enumerate(candidates):
            cv_acc, cv_cm, cv_per_cls, cv_fpr = run_train_group_cv(X_tr, y_tr, tr_clip_y, tr_groups, cand_cfg, tr_hard_neg)
            smk_r = cv_per_cls["smoke_alarm"]["recall"]
            smk_p = cv_per_cls["smoke_alarm"]["precision"]
            gas_r = cv_per_cls["gas_hissing"]["recall"]
            smk_fp_rate = cv_cm[2][0] / max(1, sum(cv_cm[2]))
            obj = (
                cv_acc
                - 2.2 * smk_fp_rate
                - 1.4 * max(0.0, cv_fpr - 0.06)
                - 1.0 * max(0.0, 0.88 - smk_r)
                - 1.2 * max(0.0, 0.86 - gas_r)
                + 0.25 * smk_p
            )
            print(f"  [CV {idx_c+1}/{len(candidates)}] MLP={cand_cfg['hidden_dims']} wd={cand_cfg['weight_decay']} drop={cand_cfg['dropout']} boost={cand_cfg['class_boost']} "
                  f"-> Acc={cv_acc*100:.2f}% FPR={cv_fpr*100:.2f}% SmkFP={cv_cm[2][0]} SmokeP={smk_p*100:.1f}% SmokeR={smk_r*100:.1f}% GasR={gas_r*100:.1f}% (score={obj:.4f})")
            if obj > best_cv_obj:
                best_cv_obj = obj
                cfg = cand_cfg
        print(f"  -> Selected CV-optimal config: MLP={cfg['hidden_dims']}, wd={cfg['weight_decay']}, drop={cfg['dropout']}, noise={cfg['feature_noise_std']}, boost={cfg['class_boost']}")
    else:
        cfg = {
            "hidden_dims": (args.h1, args.h2),
            "epochs": args.epochs,
            "lr_init": args.lr,
            "weight_decay": args.wd,
            "dropout": args.dropout,
            "label_smoothing": 0.03,
            "feature_noise_std": args.noise,
            "class_boost": (args.smoke_boost, args.gas_boost, args.normal_boost),
            "hard_neg_mult": args.hard_neg_mult,
        }

        if not args.skip_cv:
            print(f"[2/4] Running 5-fold Group CV inside train (config: MLP 40->{args.h1}->{args.h2}->3, wd={args.wd}, drop={args.dropout}, boost={cfg['class_boost']})...")
            cv_acc, cv_cm, cv_per_cls, cv_fpr = run_train_group_cv(X_tr, y_tr, tr_clip_y, tr_groups, cfg, tr_hard_neg)
            print(f"  -> Train 5-Fold Group CV Clip Acc: {cv_acc * 100:.2f}% | CV Normal FPR: {cv_fpr * 100:.2f}%")
            print(f"  -> CV Confusion Matrix: {cv_cm}")

    feat_mean = np.mean(X_tr, axis=0)
    feat_std = np.std(X_tr, axis=0) + 1e-6
    X_tr_n = ((X_tr - feat_mean) / feat_std).astype(np.float32)
    X_te_n = ((X_te - feat_mean) / feat_std).astype(np.float32)

    h1, h2 = cfg["hidden_dims"]
    print(f"[3/4] Training final TinyML MLP (40 -> {h1} -> {h2} -> 3) on full train split...")
    best_params = None
    best_score = -1e9
    for seed in [42, 77, 123, 2026]:
        cand = train_mlp(
            X_tr_n,
            y_tr,
            hidden_dims=cfg["hidden_dims"],
            seed=seed,
            epochs=cfg["epochs"],
            lr_init=cfg["lr_init"],
            weight_decay=cfg["weight_decay"],
            dropout=cfg["dropout"],
            label_smoothing=cfg["label_smoothing"],
            feature_noise_std=cfg["feature_noise_std"],
            class_boost=cfg["class_boost"],
            hard_neg_mask=tr_hard_neg,
            hard_neg_mult=cfg.get("hard_neg_mult", 1.5),
        )
        tr_probs, _ = forward_mlp(X_tr_n, cand)
        tr_clip_probs = 0.5 * (tr_probs[0::2] + tr_probs[1::2])
        tr_pred = np.argmax(tr_clip_probs, axis=1)
        tr_acc = float(np.mean(tr_pred == tr_clip_y))
        loss = -float(np.mean(np.log(np.clip(tr_probs[np.arange(len(y_tr)), y_tr], 1e-7, 1.0))))
        score = tr_acc - 0.1 * loss
        if score > best_score:
            best_score = score
            best_params = cand

    tr_w_probs, _ = forward_mlp(X_tr_n, best_params)
    tr_c_probs = 0.5 * (tr_w_probs[0::2] + tr_w_probs[1::2])
    tr_c_pred = np.argmax(tr_c_probs, axis=1)
    tr_acc, tr_cm, tr_per_cls, tr_fpr = compute_metrics(tr_clip_y, tr_c_pred)

    te_w_probs, _ = forward_mlp(X_te_n, best_params)
    te_c_probs = 0.5 * (te_w_probs[0::2] + te_w_probs[1::2])
    te_c_pred = np.argmax(te_c_probs, axis=1)
    te_acc, te_cm, te_per_cls, te_fpr = compute_metrics(te_clip_y, te_c_pred)

    te_win_pred = np.argmax(te_w_probs, axis=1)
    te_win_acc = float(np.mean(te_win_pred == y_te))

    # Full-Integer INT8 Post-Training Quantization & Parity Verification
    qparams = quantize_mlp_int8(best_params, X_tr_n)
    tr_w_probs_q = forward_mlp_int8(X_tr_n, qparams)
    tr_c_probs_q = 0.5 * (tr_w_probs_q[0::2] + tr_w_probs_q[1::2])
    tr_c_pred_q = np.argmax(tr_c_probs_q, axis=1)
    tr_acc_q, _, _, tr_fpr_q = compute_metrics(tr_clip_y, tr_c_pred_q)

    te_w_probs_q = forward_mlp_int8(X_te_n, qparams)
    te_c_probs_q = 0.5 * (te_w_probs_q[0::2] + te_w_probs_q[1::2])
    te_c_pred_q = np.argmax(te_c_probs_q, axis=1)
    te_acc_q, te_cm_q, te_per_cls_q, te_fpr_q = compute_metrics(te_clip_y, te_c_pred_q)
    te_win_acc_q = float(np.mean(np.argmax(te_w_probs_q, axis=1) == y_te))
    max_prob_diff_q = float(np.max(np.abs(te_c_probs - te_c_probs_q)))
    mean_prob_diff_q = float(np.mean(np.abs(te_c_probs - te_c_probs_q)))

    print(f"  -> Train Clip Accuracy (FP32) : {tr_acc * 100:.2f}% | INT8: {tr_acc_q * 100:.2f}% (Normal FPR: {tr_fpr_q * 100:.2f}%)")
    print(f"  -> Test Window Acc (1.0s)     : FP32={te_win_acc * 100:.2f}% | INT8={te_win_acc_q * 100:.2f}%")
    print(f"  -> REAL Test Clip Acc (1.5s)  : FP32={te_acc * 100:.2f}% | INT8={te_acc_q * 100:.2f}% (delta={(te_acc_q - te_acc) * 100:+.2f}%)")
    print(f"  -> INT8 vs FP32 Prob Diff     : mean={mean_prob_diff_q:.5f} | max={max_prob_diff_q:.5f}")
    print(f"  -> REAL Normal FPR (INT8 Test): {te_fpr_q * 100:.2f}%")
    print(f"  -> INT8 Test Confusion Matrix (rows=true, cols=pred {CLASSES}): {te_cm_q}")
    for c_name, stats in te_per_cls_q.items():
        print(f"     [{c_name:11s}] P={stats['precision']:.4f} R={stats['recall']:.4f} F1={stats['f1_score']:.4f} (n={stats['support']})")

    gate_acc = te_acc_q >= 0.85
    gate_fpr = te_fpr_q <= 0.10
    gate_smk = te_per_cls_q["smoke_alarm"]["recall"] >= 0.85
    gate_gas = te_per_cls_q["gas_hissing"]["recall"] >= 0.85
    gate_pass = gate_acc and gate_fpr and gate_smk and gate_gas
    print(f"  -> QUALITY GATE (INT8): {'PASS' if gate_pass else 'FAIL'} "
          f"[Acc>=85%:{gate_acc} ({te_acc_q*100:.1f}%), NormalFPR<=10%:{gate_fpr} ({te_fpr_q*100:.1f}%), "
          f"SmokeR>=85%:{gate_smk} ({te_per_cls_q['smoke_alarm']['recall']*100:.1f}%), "
          f"GasR>=85%:{gate_gas} ({te_per_cls_q['gas_hissing']['recall']*100:.1f}%)]")

    print("\n  -> Simulated YOLO_CONFIDENCE_THRESHOLD Sweep on INT8 Test Clips (for C++ smoother guidance):")
    for th in [0.60, 0.65, 0.70, 0.75]:
        th_preds = []
        for pr in te_c_probs_q:
            best = int(np.argmax(pr))
            th_preds.append(2 if (best != 2 and pr[best] < th) else best)
        th_acc, _, th_pc, th_fpr = compute_metrics(te_clip_y, np.array(th_preds))
        print(f"     th={th:.2f} -> TestAcc={th_acc*100:.2f}% | NormalFPR={th_fpr*100:.2f}% | SmokeR={th_pc['smoke_alarm']['recall']*100:.1f}% | GasR={th_pc['gas_hissing']['recall']*100:.1f}%")

    print("\n  -> Misclassified INT8 Test Clips Breakdown:")
    mis_list = []
    for idx, (yt, yp) in enumerate(zip(te_clip_y, te_c_pred_q)):
        if yt != yp:
            clip_fn = os.path.basename(te_paths[idx])
            m = meta_map.get(clip_fn, {})
            probs_fmt = [round(float(x), 3) for x in te_c_probs_q[idx]]
            info = {
                "clip_id": clip_fn,
                "true": CLASSES[yt],
                "pred": CLASSES[yp],
                "probs": probs_fmt,
                "source_dataset": m.get("source_dataset", "?"),
                "original_filename": m.get("original_filename", "?"),
                "labels": m.get("labels", "?"),
            }
            mis_list.append(info)
            print(f"     * {clip_fn} | true={info['true']:11s} -> pred={info['pred']:11s} | probs={probs_fmt} | src={info['source_dataset']} ({info['original_filename']}, labels={info['labels']})")

    print(f"\n[4/4] Exporting REAL INT8 C/C++ ESP32-S3 header -> {MODEL_HEADER_PATH}")
    export_c_header(qparams, feat_mean, feat_std, te_acc, te_acc_q, cfg["hidden_dims"], confidence_threshold=0.70)

    h1, h2 = cfg["hidden_dims"]
    param_count = N_FEATURES * h1 + h1 + h1 * h2 + h2 + h2 * len(CLASSES) + len(CLASSES)
    int8_bytes = qparams["int8_weights_biases_bytes"]
    int8_total_bytes = qparams["int8_total_bytes"]

    report = {
        "model_architecture": f"MFE (24 Mel shape bands + 16 spectral/temporal stats = 40-D, 125-7800 Hz) + REAL INT8 Quantized MLP (40-{h1}-{h2}-3)",
        "quantization": "TFLite Micro Full-Integer INT8 (symmetric per-channel int8 weights [-127,127], asymmetric int8 ReLU activations [-128,127] zp=-128, int32 MACs & biases)",
        "classes": CLASSES,
        "sampling_rate_hz": TARGET_SR,
        "window_ms": 1000,
        "window_stride_ms": 500,
        "clip_duration_ms": 1500,
        "train_clips": int(len(tr_clips)),
        "test_clips": int(len(te_clips)),
        "train_clip_accuracy_fp32": round(float(tr_acc), 4),
        "train_clip_accuracy": round(float(tr_acc_q), 4),
        "test_window_accuracy_fp32": round(float(te_win_acc), 4),
        "test_window_accuracy": round(float(te_win_acc_q), 4),
        "test_clip_accuracy_fp32": round(float(te_acc), 4),
        "test_clip_accuracy": round(float(te_acc_q), 4),
        "int8_vs_fp32_acc_delta": round(float(te_acc_q - te_acc), 4),
        "int8_vs_fp32_mean_prob_diff": round(float(mean_prob_diff_q), 5),
        "int8_vs_fp32_max_prob_diff": round(float(max_prob_diff_q), 5),
        "test_normal_fpr": round(float(te_fpr_q), 4),
        "quality_gate_pass": bool(gate_pass),
        "test_confusion_matrix": te_cm_q,
        "test_per_class_metrics": te_per_cls_q,
        "misclassified_test_clips": mis_list,
        "param_count": param_count,
        "float32_weights_bytes": param_count * 4,
        "int8_weights_bytes": int8_bytes,
        "int8_total_bytes_with_scales": int8_total_bytes,
        "training_seconds": round(time.time() - t0, 2),
        "hyperparameters": {
            "hidden_dims": list(cfg["hidden_dims"]),
            "epochs": cfg["epochs"],
            "lr_init": cfg["lr_init"],
            "weight_decay": cfg["weight_decay"],
            "dropout": cfg["dropout"],
            "feature_noise_std": cfg["feature_noise_std"],
            "class_boost": list(cfg["class_boost"]),
            "hard_neg_mult": cfg.get("hard_neg_mult", 1.35),
        },
    }
    with open(REPORT_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"  Evaluation report saved to: {REPORT_JSON_PATH}")


if __name__ == "__main__":
    main()
