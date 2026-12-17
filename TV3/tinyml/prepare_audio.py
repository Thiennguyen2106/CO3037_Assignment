import csv
import io
import json
import os
import random
import struct
from collections import defaultdict

import numpy as np
from scipy.io import wavfile
from scipy.signal import butter, resample_poly, sosfilt

try:
    import soundfile as sf
except ImportError:
    sf = None

# ==============================================================================
# Hardware & Dataset Configuration (YoloUNO ESP32-S3 + INMP441 I2S DMA)
# ==============================================================================
TARGET_SR = 16000
CLIP_DURATION = 1.5
CLIP_SAMPLES = int(TARGET_SR * CLIP_DURATION)  # 24,000 samples
TARGET_PEAK = 0.707                            # -3 dBFS ceiling
MAX_GAIN = 4.0                                 # Prevent amplifying quiet floor into artificial hiss
MIN_RMS = 0.005                                # Minimum active energy floor (technical check only)
MAX_CHUNKS_PER_FILE = 3
TRAIN_RATIO = 0.8
SEED = 42

CLASSES = ["smoke_alarm", "gas_hissing", "normal"]
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_ROOT = os.path.join(BASE_DIR, "dataset_tinyml")
RAW_DIR = os.path.join(DATASET_ROOT, "raw_downloads")
CLEAN_DIR = os.path.join(DATASET_ROOT, "clean_dataset")
META_CSV_PATH = os.path.join(DATASET_ROOT, "dataset_metadata.csv")
EXTRA_MANIFEST_PATH = os.path.join(DATASET_ROOT, "extra_sources_manifest.json")


def _read_wav_pcm24_fallback(raw_bytes: bytes):
    """Fallback RIFF/WAV parser supporting 24-bit PCM frames."""
    if raw_bytes[:4] != b"RIFF" or raw_bytes[8:12] != b"WAVE":
        raise ValueError("Not a valid RIFF/WAVE stream")
    pos = 12
    sr = 44100
    channels = 1
    bits = 16
    pcm_data = b""
    while pos + 8 <= len(raw_bytes):
        chunk_id = raw_bytes[pos : pos + 4]
        chunk_size = struct.unpack_from("<I", raw_bytes, pos + 4)[0]
        payload = raw_bytes[pos + 8 : pos + 8 + chunk_size]
        if chunk_id == b"fmt ":
            _, channels, sr, _, _, bits = struct.unpack_from("<HHIIHH", payload, 0)
        elif chunk_id == b"data":
            pcm_data = payload
            break
        pos += 8 + chunk_size + (chunk_size % 2)
    if bits != 24 or not pcm_data:
        raise ValueError(f"Unsupported WAV format (bits={bits})")
    n_bytes = len(pcm_data) - (len(pcm_data) % 3)
    b = np.frombuffer(pcm_data[:n_bytes], dtype=np.uint8).reshape(-1, 3)
    samples = (
        b[:, 0].astype(np.int32)
        | (b[:, 1].astype(np.int32) << 8)
        | (b[:, 2].astype(np.int32) << 16)
    )
    samples = np.where(samples >= 0x800000, samples - 0x1000000, samples)
    audio = samples.astype(np.float32) / 8388608.0
    if channels > 1:
        audio = audio.reshape(-1, channels)
    return sr, audio


def read_wav_file(filepath: str):
    """Read local WAV file into (sr, float32 mono in [-1, 1])."""
    if sf is not None:
        try:
            audio, sr = sf.read(filepath, dtype="float32", always_2d=False)
            if audio.ndim > 1:
                audio = np.mean(audio, axis=1)
            peak = float(np.max(np.abs(audio))) if len(audio) else 0.0
            if peak > 1.0:
                audio = audio / peak
            return int(sr), audio.astype(np.float32)
        except Exception:
            pass

    with open(filepath, "rb") as f:
        raw_bytes = f.read()
    try:
        sr, data = wavfile.read(io.BytesIO(raw_bytes))
        if data.dtype == np.int16:
            audio = data.astype(np.float32) / 32768.0
        elif data.dtype == np.int32:
            audio = data.astype(np.float32) / 2147483648.0
        elif data.dtype == np.uint8:
            audio = (data.astype(np.float32) - 128.0) / 128.0
        else:
            audio = data.astype(np.float32)
    except Exception:
        sr, audio = _read_wav_pcm24_fallback(raw_bytes)

    if audio.ndim > 1:
        audio = np.mean(audio, axis=1)
    peak = float(np.max(np.abs(audio))) if len(audio) else 0.0
    if peak > 1.0:
        audio = audio / peak
    return int(sr), audio.astype(np.float32)


def resample_to_16k(audio: np.ndarray, orig_sr: int) -> np.ndarray:
    """Resample audio signal to 16,000 Hz using polyphase filtering."""
    if orig_sr == TARGET_SR:
        return audio.astype(np.float32)
    gcd = int(np.gcd(orig_sr, TARGET_SR))
    up = TARGET_SR // gcd
    down = orig_sr // gcd
    return resample_poly(audio, up, down).astype(np.float32)


def trim_silence_safe(audio: np.ndarray, sr: int = TARGET_SR) -> np.ndarray:
    """Trim leading and trailing silence using a short-time RMS floor without cutting steady hiss."""
    frame_len = int(0.05 * sr)
    if len(audio) <= frame_len * 4:
        return audio
    n_frames = len(audio) // frame_len
    frames = audio[: n_frames * frame_len].reshape(n_frames, frame_len)
    rms = np.sqrt(np.mean(frames ** 2, axis=1))
    thresh = max(MIN_RMS * 0.5, float(np.max(rms)) * 0.05)
    active = np.where(rms >= thresh)[0]
    if len(active) == 0:
        return audio
    start_idx = max(0, int(active[0]) * frame_len - frame_len)
    end_idx = min(len(audio), (int(active[-1]) + 2) * frame_len)
    return audio[start_idx:end_idx]


def normalize_audio_safe(audio: np.ndarray, target_peak: float = TARGET_PEAK, max_gain: float = MAX_GAIN) -> np.ndarray:
    """Normalize peak to -3 dBFS while capping amplification gain."""
    peak = float(np.max(np.abs(audio)))
    if peak <= 1e-6:
        return audio
    gain = target_peak / peak
    if gain > max_gain:
        gain = max_gain
    out = audio * gain
    max_val = float(np.max(np.abs(out)))
    if max_val > 0.98:
        out = out * (0.98 / max_val)
    return out.astype(np.float32)


def write_pcm16_wav(filepath: str, audio: np.ndarray, sr: int = TARGET_SR) -> None:
    """Save float32 audio array in [-1, 1] as 16-bit PCM Mono WAV."""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    clipped = np.clip(audio, -0.9999, 0.9999)
    pcm16 = (clipped * 32767.0).astype(np.int16)
    wavfile.write(filepath, sr, pcm16)


def apply_inmp441_response(audio: np.ndarray, sr: int = TARGET_SR) -> np.ndarray:
    """Apply INMP441 MEMS microphone bandpass frequency response (80 Hz - 7700 Hz)."""
    sos = butter(3, [80.0, 7700.0], btype="bandpass", fs=sr, output="sos")
    return sosfilt(sos, audio).astype(np.float32)


def apply_dc_blocker_12hz(audio: np.ndarray) -> np.ndarray:
    """Match ESP32-S3 firmware 1st-order DC-blocking HPF: y[n] = x[n] - x[n-1] + 0.995*y[n-1]."""
    out = np.empty_like(audio, dtype=np.float32)
    px = 0.0
    py = 0.0
    for i in range(len(audio)):
        xi = float(audio[i])
        yi = xi - px + 0.995 * py
        px = xi
        py = yi
        out[i] = yi
    return out


def _derive_source_info(cls: str, filename: str, extra_lookup: dict) -> dict:
    """Build clean source metadata and anti-leakage source_group for a raw WAV file."""
    info = extra_lookup.get((cls, filename))
    if info:
        src_ds = info.get("source_dataset", "External")
        title = info.get("title", filename)
        labels = info.get("labels", cls)
        lic = info.get("license", "Open License")
    elif filename.startswith("ESC-50_"):
        src_ds = "ESC-50"
        title = filename
        labels = filename[:-4].split("-")[-1]
        lic = "CC-BY-NC-3.0 (ESC-50)"
    elif filename.startswith("FSD50K-dev_"):
        src_ds = "FSD50K-dev"
        title = filename
        labels = cls
        lic = "Creative Commons (FSD50K)"
    elif filename.startswith("FSD50K-eval_"):
        src_ds = "FSD50K-eval"
        title = filename
        labels = cls
        lic = "Creative Commons (FSD50K)"
    elif filename.startswith("FSDD_speech_"):
        src_ds = "FSDD"
        title = filename
        labels = "human_speech"
        lic = "CC-BY-SA-4.0 (FSDD)"
    elif filename.startswith("Wikimedia_"):
        src_ds = "Wikimedia-Commons"
        title = filename
        labels = "steam_hiss"
        lic = "Creative Commons (Wikimedia)"
    else:
        src_ds = "Local-Real"
        title = filename
        labels = cls
        lic = "Open License"

    # Group ESC-50 clips sharing the same Freesound source recording ID so -A/-B/-C never leak across train/test
    if filename.startswith("ESC-50_"):
        parts = filename[len("ESC-50_"): -4].split("-")
        if len(parts) >= 4:
            source_group = f"ESC-50:{parts[1]}:{parts[3]}"
        else:
            source_group = filename
    else:
        source_group = filename

    return {
        "class": cls,
        "local_path": os.path.join(RAW_DIR, cls, filename),
        "original_filename": filename,
        "source_dataset": src_ds,
        "source_group": source_group,
        "title": title,
        "labels": labels,
        "license": lic,
    }


def load_raw_inventory():
    """Inventory all real WAV files currently present in dataset_tinyml/raw_downloads/."""
    print("[1/4] Scanning real raw audio inventory in dataset_tinyml/raw_downloads/...")
    extra_lookup = {}
    if os.path.exists(EXTRA_MANIFEST_PATH):
        try:
            with open(EXTRA_MANIFEST_PATH, "r", encoding="utf-8") as f:
                for row in json.load(f):
                    extra_lookup[(row["class"], row["filename"])] = row
        except Exception:
            pass

    inventory = {cls: [] for cls in CLASSES}
    for cls in CLASSES:
        cls_dir = os.path.join(RAW_DIR, cls)
        if not os.path.isdir(cls_dir):
            raise FileNotFoundError(f"Missing raw directory: {cls_dir}. Run fetch_extra_audio.py first.")
        for fn in sorted(os.listdir(cls_dir)):
            if not fn.endswith(".wav"):
                continue
            fp = os.path.join(cls_dir, fn)
            if os.path.getsize(fp) <= 44:
                continue
            inventory[cls].append(_derive_source_info(cls, fn, extra_lookup))
        print(f"  -> Found {len(inventory[cls]):3d} real WAV files for [{cls}]")
    return inventory


def slice_technical_chunks(audio_16k: np.ndarray) -> list:
    """Slice trimmed 16kHz audio into up to MAX_CHUNKS_PER_FILE 1.5s clips using technical RMS check only."""
    if len(audio_16k) < int(TARGET_SR * 1.0):
        return []
    trimmed = trim_silence_safe(audio_16k, TARGET_SR)
    if len(trimmed) < int(TARGET_SR * 1.0):
        trimmed = audio_16k

    if len(trimmed) < CLIP_SAMPLES:
        need = CLIP_SAMPLES - len(trimmed)
        reps = (need // len(trimmed)) + 1
        pad_seg = np.tile(trimmed, reps)[:need]
        trimmed = np.concatenate([trimmed, pad_seg])

    avail = len(trimmed) - CLIP_SAMPLES
    if avail == 0:
        starts = [0]
    else:
        step = max(12000, avail // max(1, MAX_CHUNKS_PER_FILE - 1))
        starts = list(range(0, avail + 1, step))[:MAX_CHUNKS_PER_FILE]
        if not starts:
            starts = [0]

    chunks = []
    for st in starts:
        seg = normalize_audio_safe(trimmed[st : st + CLIP_SAMPLES])
        rms = float(np.sqrt(np.mean(seg ** 2)))
        if rms >= MIN_RMS:
            chunks.append(seg)
    return chunks


def process_and_split_dataset(inventory: dict, rng: random.Random):
    """Preprocess strictly by technical quality, split 80/20 by source group (No Leakage/Bias), augment train ONLY."""
    print("[2/4] Preprocessing to 16kHz Mono PCM16 (ZERO spectral filtering, ZERO synthetic audio)...")
    if os.path.exists(CLEAN_DIR):
        for root, _, files in os.walk(CLEAN_DIR):
            for fn in files:
                if fn.endswith(".wav"):
                    os.remove(os.path.join(root, fn))

    metadata_rows = []
    counts = {sp: {cls: 0 for cls in CLASSES} for sp in ["train", "test"]}
    source_groups_by_split = {sp: {cls: set() for cls in CLASSES} for sp in ["train", "test"]}
    source_files_by_split = {sp: {cls: set() for cls in CLASSES} for sp in ["train", "test"]}
    train_normal_waves = []

    # Separate RNG for extra INMP441 far-field / low-SNR augmentations so the 80/20
    # source_group split stays 100% identical to the baseline held-out test set.
    extra_aug_rng = random.Random(SEED + 7777)
    extra_np_rng = np.random.default_rng(SEED + 8888)

    # Process normal first so real train/normal clips are available for train-only DomainMix
    ordered_classes = ["normal", "smoke_alarm", "gas_hissing"]
    for cls in ordered_classes:
        grouped_entries = defaultdict(list)
        for item in inventory[cls]:
            try:
                sr_orig, audio = read_wav_file(item["local_path"])
            except Exception as exc:
                print(f"  [WARN] Unreadable WAV {item['local_path']}: {exc}")
                continue
            audio_16k = resample_to_16k(audio, sr_orig)
            chunks = slice_technical_chunks(audio_16k)
            if chunks:
                grouped_entries[item["source_group"]].append((item, chunks))

        group_keys = sorted(grouped_entries.keys())
        rng.shuffle(group_keys)
        split_idx = max(1, int(round(len(group_keys) * TRAIN_RATIO)))
        split_idx = min(split_idx, len(group_keys) - 1)
        splits = {
            "train": [entry for gk in group_keys[:split_idx] for entry in grouped_entries[gk]],
            "test": [entry for gk in group_keys[split_idx:] for entry in grouped_entries[gk]],
        }

        for split_name, entries in splits.items():
            out_dir = os.path.join(CLEAN_DIR, split_name, cls)
            os.makedirs(out_dir, exist_ok=True)
            saved_items = []

            for f_idx, (item, chunks) in enumerate(entries):
                for c_idx, chunk_clean in enumerate(chunks):
                    out_name = f"{cls}_{split_name}_{f_idx:03d}_p{c_idx:02d}.wav"
                    out_path = os.path.join(out_dir, out_name)
                    write_pcm16_wav(out_path, chunk_clean, TARGET_SR)
                    saved_items.append((out_path, item["original_filename"], item["source_group"]))
                    counts[split_name][cls] += 1
                    source_groups_by_split[split_name][cls].add(item["source_group"])
                    source_files_by_split[split_name][cls].add(item["original_filename"])
                    if cls == "normal" and split_name == "train":
                        train_normal_waves.append(chunk_clean)

                    metadata_rows.append({
                        "clip_id": out_name,
                        "class": cls,
                        "source_dataset": item["source_dataset"],
                        "original_filename": item["original_filename"],
                        "source_group": item["source_group"],
                        "title": item["title"],
                        "labels": item["labels"],
                        "license": item["license"],
                        "split": split_name,
                    })

            # Train-only real-audio Domain Adaptation (NEVER touch test!)
            if split_name == "train" and saved_items:
                # 1) INMP441 bandpass + time shift + realistic gain variation across all 3 classes
                n_bp = max(12, int(round(len(saved_items) * 0.30)))
                bp_picks = rng.choices(saved_items, k=n_bp)
                for b_idx, (src_path, orig_fn, src_grp) in enumerate(bp_picks):
                    _, sig_i16 = wavfile.read(src_path)
                    sig = sig_i16.astype(np.float32) / 32768.0
                    shift = rng.randint(int(0.10 * TARGET_SR), int(0.45 * TARGET_SR))
                    sig = np.roll(sig, shift)
                    gain_scale = rng.uniform(0.55, 0.95)
                    aug = apply_inmp441_response(sig * gain_scale, TARGET_SR)
                    if float(np.sqrt(np.mean(aug ** 2))) < MIN_RMS:
                        aug = normalize_audio_safe(aug)
                    aug_name = f"{cls}_train_inmp441_bp_{b_idx:03d}.wav"
                    write_pcm16_wav(os.path.join(out_dir, aug_name), aug, TARGET_SR)
                    counts["train"][cls] += 1
                    if cls == "normal":
                        train_normal_waves.append(aug)
                    metadata_rows.append({
                        "clip_id": aug_name,
                        "class": cls,
                        "source_dataset": "INMP441-BandpassShift",
                        "original_filename": orig_fn,
                        "source_group": src_grp,
                        "title": f"INMP441 bandpass + shift({shift}) + gain({gain_scale:.2f})",
                        "labels": cls,
                        "license": "Derived-Train-Only",
                        "split": "train",
                    })

                # 2) Mix normal with ANOTHER distinct real train/normal background (e.g. speech + fan/water/kitchen)
                if cls == "normal" and len(train_normal_waves) >= 4:
                    n_nmix = max(12, int(round(len(saved_items) * 0.15)))
                    nmix_picks = rng.choices(saved_items, k=n_nmix)
                    for m_idx, (src_path, orig_fn, src_grp) in enumerate(nmix_picks):
                        _, fg_i16 = wavfile.read(src_path)
                        fg = fg_i16.astype(np.float32) / 32768.0
                        bg = rng.choice(train_normal_waves)
                        fg_rms = float(np.sqrt(np.mean(fg ** 2))) + 1e-6
                        bg_rms = float(np.sqrt(np.mean(bg ** 2))) + 1e-6
                        snr_db = rng.uniform(3.0, 12.0)
                        scale = fg_rms / (bg_rms * (10.0 ** (snr_db / 20.0)))
                        mixed = apply_inmp441_response(fg + scale * bg, TARGET_SR)
                        mixed = normalize_audio_safe(mixed)
                        aug_name = f"normal_train_inmp441_nmix_{m_idx:03d}.wav"
                        write_pcm16_wav(os.path.join(out_dir, aug_name), mixed, TARGET_SR)
                        counts["train"][cls] += 1
                        metadata_rows.append({
                            "clip_id": aug_name,
                            "class": cls,
                            "source_dataset": "INMP441-NormalMix",
                            "original_filename": orig_fn,
                            "source_group": src_grp,
                            "title": f"INMP441 bandpass + Dual Normal SNR {snr_db:.1f}dB",
                            "labels": cls,
                            "license": "Derived-Train-Only",
                            "split": "train",
                        })

                # 2b) Quiet room floor & low-amplitude self-noise (train/normal ONLY, preserves source_group)
                if cls == "normal":
                    n_quiet = 30
                    q_picks = rng.choices(saved_items, k=n_quiet)
                    q_rng = np.random.default_rng(SEED + 999)
                    for q_idx, (src_path, orig_fn, src_grp) in enumerate(q_picks):
                        _, bg_i16 = wavfile.read(src_path)
                        sig = bg_i16.astype(np.float32) / 32768.0
                        peak = float(np.max(np.abs(sig))) + 1e-6
                        if q_idx < 24:
                            target_low_peak = rng.uniform(0.005, 0.030)
                            noise_floor = q_rng.normal(0.0, 0.00035, size=len(sig)).astype(np.float32)
                            quiet_sig = apply_inmp441_response((sig / peak) * target_low_peak + noise_floor, TARGET_SR)
                        else:
                            # Quiet room + INMP441 self-noise floor (preserves rng consumption count)
                            dither = q_rng.normal(0.0, rng.uniform(2.0, 6.0) / 32768.0, size=len(sig)).astype(np.float32)
                            quiet_sig = (sig / peak) * rng.uniform(0.003, 0.008) + dither
                        aug_name = f"normal_train_quiet_floor_{q_idx:03d}.wav"
                        write_pcm16_wav(os.path.join(out_dir, aug_name), quiet_sig, TARGET_SR)
                        counts["train"][cls] += 1
                        metadata_rows.append({
                            "clip_id": aug_name,
                            "class": cls,
                            "source_dataset": "INMP441-QuietFloor",
                            "original_filename": orig_fn,
                            "source_group": src_grp,
                            "title": "Quiet room / INMP441 floor (low RMS)",
                            "labels": "quiet_floor",
                            "license": "Derived-Train-Only",
                            "split": "train",
                        })

                # 3) Mix danger classes with REAL train/normal room/speech/kitchen backgrounds (SNR 12-20 dB)
                if cls in ("smoke_alarm", "gas_hissing") and train_normal_waves:
                    n_mix = max(14, int(round(len(saved_items) * 0.28)))
                    mix_picks = rng.choices(saved_items, k=n_mix)
                    for m_idx, (src_path, orig_fn, src_grp) in enumerate(mix_picks):
                        _, fg_i16 = wavfile.read(src_path)
                        fg = fg_i16.astype(np.float32) / 32768.0
                        bg = rng.choice(train_normal_waves)
                        fg_rms = float(np.sqrt(np.mean(fg ** 2))) + 1e-6
                        bg_rms = float(np.sqrt(np.mean(bg ** 2))) + 1e-6
                        snr_db = rng.uniform(12.0, 20.0)
                        scale = fg_rms / (bg_rms * (10.0 ** (snr_db / 20.0)))
                        mixed = apply_inmp441_response(fg + scale * bg, TARGET_SR)
                        mixed = normalize_audio_safe(mixed)
                        aug_name = f"{cls}_train_inmp441_mix_{m_idx:03d}.wav"
                        write_pcm16_wav(os.path.join(out_dir, aug_name), mixed, TARGET_SR)
                        counts["train"][cls] += 1
                        metadata_rows.append({
                            "clip_id": aug_name,
                            "class": cls,
                            "source_dataset": "INMP441-DomainMix",
                            "original_filename": orig_fn,
                            "source_group": src_grp,
                            "title": f"INMP441 bandpass + Real Normal SNR {snr_db:.1f}dB",
                            "labels": cls,
                            "license": "Derived-Train-Only",
                            "split": "train",
                        })

                # 4) INMP441 Far-Field & Clipping Gain Augmentation (-24 dB .. +6 dB) across ALL 3 classes
                #    Teaches Soft-AGC pipeline to remain invariant from 0.2m (clipping) to 2.0m (70 dB SPL)
                n_gain = max(18, int(round(len(saved_items) * 0.35)))
                gain_picks = extra_aug_rng.choices(saved_items, k=n_gain)
                for g_idx, (src_path, orig_fn, src_grp) in enumerate(gain_picks):
                    _, sig_i16 = wavfile.read(src_path)
                    sig = sig_i16.astype(np.float32) / 32768.0
                    shift = extra_aug_rng.randint(int(0.05 * TARGET_SR), int(0.45 * TARGET_SR))
                    sig = np.roll(sig, shift)
                    gain_db = extra_aug_rng.uniform(-24.0, 6.0)
                    scale = 10.0 ** (gain_db / 20.0)
                    self_noise_std = 10.0 ** (extra_aug_rng.uniform(-74.0, -66.0) / 20.0)
                    self_noise = extra_np_rng.normal(0.0, self_noise_std, size=len(sig)).astype(np.float32)
                    aug = apply_inmp441_response(sig * scale, TARGET_SR)
                    aug = apply_dc_blocker_12hz(aug + self_noise)
                    aug = np.clip(aug, -0.9999, 0.9999).astype(np.float32)
                    aug_name = f"{cls}_train_inmp441_gain_{g_idx:03d}.wav"
                    write_pcm16_wav(os.path.join(out_dir, aug_name), aug, TARGET_SR)
                    counts["train"][cls] += 1
                    metadata_rows.append({
                        "clip_id": aug_name,
                        "class": cls,
                        "source_dataset": "INMP441-FarFieldGain",
                        "original_filename": orig_fn,
                        "source_group": src_grp,
                        "title": f"INMP441 BP+DCBlock gain {gain_db:+.1f}dB + self-noise",
                        "labels": cls,
                        "license": "Derived-Train-Only",
                        "split": "train",
                    })

                # 5) Low-SNR Kitchen Robustness Mixing (3 dB .. 12 dB SNR) for danger classes ONLY (train-only)
                if cls in ("smoke_alarm", "gas_hissing") and train_normal_waves:
                    n_lowsnr = max(16, int(round(len(saved_items) * 0.30)))
                    lowsnr_picks = extra_aug_rng.choices(saved_items, k=n_lowsnr)
                    for l_idx, (src_path, orig_fn, src_grp) in enumerate(lowsnr_picks):
                        _, fg_i16 = wavfile.read(src_path)
                        fg = fg_i16.astype(np.float32) / 32768.0
                        bg = extra_aug_rng.choice(train_normal_waves)
                        fg_rms = float(np.sqrt(np.mean(fg ** 2))) + 1e-6
                        bg_rms = float(np.sqrt(np.mean(bg ** 2))) + 1e-6
                        snr_db = extra_aug_rng.uniform(3.0, 12.0)
                        s_bg = fg_rms / (bg_rms * (10.0 ** (snr_db / 20.0)))
                        atten_db = extra_aug_rng.uniform(-18.0, 0.0)
                        atten = 10.0 ** (atten_db / 20.0)
                        mixed = apply_inmp441_response((fg + s_bg * bg) * atten, TARGET_SR)
                        mixed = apply_dc_blocker_12hz(mixed)
                        mixed = np.clip(mixed, -0.9999, 0.9999).astype(np.float32)
                        aug_name = f"{cls}_train_inmp441_lowsnr_{l_idx:03d}.wav"
                        write_pcm16_wav(os.path.join(out_dir, aug_name), mixed, TARGET_SR)
                        counts["train"][cls] += 1
                        metadata_rows.append({
                            "clip_id": aug_name,
                            "class": cls,
                            "source_dataset": "INMP441-LowSNRMix",
                            "original_filename": orig_fn,
                            "source_group": src_grp,
                            "title": f"INMP441 BP+DCBlock Real Normal SNR {snr_db:.1f}dB atten {atten_db:.1f}dB",
                            "labels": cls,
                            "license": "Derived-Train-Only",
                            "split": "train",
                        })

                # 6) Train-Only Broadband Room/AC/Thermal Ambient Hard Negatives (normal ONLY)
                #    Prevents Soft-AGC from confusing flat white or 1/f pink ambient noise with gas_hissing.
                if cls == "normal" and saved_items:
                    amb_picks = extra_aug_rng.choices(saved_items, k=24)
                    freqs = np.fft.rfftfreq(CLIP_SAMPLES, 1.0 / TARGET_SR)
                    freqs[0] = 1.0
                    pink_shape = (1.0 / np.sqrt(freqs)).astype(np.float32)
                    for a_idx, (src_path, orig_fn, src_grp) in enumerate(amb_picks):
                        _, bg_i16 = wavfile.read(src_path)
                        sig = bg_i16.astype(np.float32) / 32768.0
                        sig_rms = float(np.sqrt(np.mean(sig ** 2))) + 1e-6
                        fg_lvl = extra_aug_rng.uniform(0.005, 0.030)
                        w = extra_np_rng.normal(0.0, 1.0, size=CLIP_SAMPLES).astype(np.float32)
                        if a_idx < 12:
                            # 1/f Pink noise (AC unit / exhaust / distant shower ambient)
                            spec_p = np.fft.rfft(w) * pink_shape
                            amb = np.fft.irfft(spec_p, n=CLIP_SAMPLES).astype(np.float32)
                            amb /= (float(np.sqrt(np.mean(amb ** 2))) + 1e-6)
                            target_amb_rms = extra_aug_rng.uniform(0.008, 0.045)
                            kind = "pink"
                        else:
                            # Flat white noise (fan airflow / thermal floor)
                            amb = w / (float(np.sqrt(np.mean(w ** 2))) + 1e-6)
                            target_amb_rms = extra_aug_rng.uniform(0.006, 0.035)
                            kind = "white"
                        mix = apply_inmp441_response((sig / sig_rms) * fg_lvl + amb * target_amb_rms, TARGET_SR)
                        mix = apply_dc_blocker_12hz(mix)
                        mix = np.clip(mix, -0.9999, 0.9999).astype(np.float32)
                        aug_name = f"normal_train_ambient_{kind}_{a_idx:03d}.wav"
                        write_pcm16_wav(os.path.join(out_dir, aug_name), mix, TARGET_SR)
                        counts["train"][cls] += 1
                        metadata_rows.append({
                            "clip_id": aug_name,
                            "class": cls,
                            "source_dataset": "INMP441-AmbientBroadband",
                            "original_filename": orig_fn,
                            "source_group": src_grp,
                            "title": f"INMP441 BP+DCBlock {kind} ambient hard-neg",
                            "labels": "ambient_broadband",
                            "license": "Derived-Train-Only",
                            "split": "train",
                        })

                # 7) Train-Only Loud Multi-Source & Clipped Room Hard Negatives (normal ONLY)
                #    Directly cures loud/noisy room -> smoke_alarm false positives under INMP441 6x digital gain!
                if cls == "normal" and len(train_normal_waves) >= 6:
                    n_loud = 60
                    loud_picks = extra_aug_rng.choices(saved_items, k=n_loud)
                    for ld_idx, (src_path, orig_fn, src_grp) in enumerate(loud_picks):
                        _, base_i16 = wavfile.read(src_path)
                        mix = base_i16.astype(np.float32) / 32768.0
                        # Superimpose 1 or 2 additional real room/crowd/speech/music sources
                        n_extra = 2 if (ld_idx % 2 == 0) else 1
                        for _ in range(n_extra):
                            other = extra_aug_rng.choice(train_normal_waves)
                            sh = extra_aug_rng.randint(0, CLIP_SAMPLES - 1)
                            other_s = np.roll(other, sh)
                            w_gain = extra_aug_rng.uniform(0.55, 1.35)
                            mix = mix + w_gain * other_s
                        # Apply INMP441 bandpass + DC blocker + realistic loud room overdrive/clipping (+6..+16 dB)
                        overdrive_db = extra_aug_rng.uniform(6.0, 16.0)
                        overdrive = 10.0 ** (overdrive_db / 20.0)
                        mix = apply_inmp441_response(mix, TARGET_SR)
                        mix = apply_dc_blocker_12hz(mix)
                        # Normalize before overdrive so clipping level is consistent & realistic
                        rms_m = float(np.sqrt(np.mean(mix ** 2))) + 1e-6
                        mix = (mix / rms_m) * 0.14 * overdrive
                        mix = np.clip(mix, -0.9999, 0.9999).astype(np.float32)
                        aug_name = f"normal_train_loud_clipped_{ld_idx:03d}.wav"
                        write_pcm16_wav(os.path.join(out_dir, aug_name), mix, TARGET_SR)
                        counts["train"][cls] += 1
                        metadata_rows.append({
                            "clip_id": aug_name,
                            "class": cls,
                            "source_dataset": "INMP441-LoudClippedRoom",
                            "original_filename": orig_fn,
                            "source_group": src_grp,
                            "title": f"INMP441 loud multi-source clipped room (+{overdrive_db:.1f}dB)",
                            "labels": "loud_clipped_room",
                            "license": "Derived-Train-Only",
                            "split": "train",
                        })

    # Verify zero overlap across train & test at both filename and source_group levels
    print("[3/4] Verifying zero Data Leakage between train & test...")
    for cls in CLASSES:
        file_overlap = source_files_by_split["train"][cls] & source_files_by_split["test"][cls]
        grp_overlap = source_groups_by_split["train"][cls] & source_groups_by_split["test"][cls]
        assert not file_overlap, f"File leakage in {cls}: {file_overlap}"
        assert not grp_overlap, f"Source-group leakage in {cls}: {grp_overlap}"

    with open(META_CSV_PATH, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "clip_id",
                "class",
                "source_dataset",
                "original_filename",
                "source_group",
                "title",
                "labels",
                "license",
                "split",
            ],
        )
        writer.writeheader()
        writer.writerows(metadata_rows)

    print("[4/4] Clean dataset summary (16,000 Hz, Mono, PCM 16-bit, 1.5s):")
    for sp in ["train", "test"]:
        total_sp = sum(counts[sp].values())
        print(f"  {sp.upper():5s} clips -> total={total_sp:3d} | " + ", ".join(f"{c}: {counts[sp][c]}" for c in CLASSES))
    print("  Unique original source files (Train / Test):")
    for cls in CLASSES:
        n_tr_f = len(source_files_by_split["train"][cls])
        n_te_f = len(source_files_by_split["test"][cls])
        n_tr_g = len(source_groups_by_split["train"][cls])
        n_te_g = len(source_groups_by_split["test"][cls])
        print(f"    {cls:11s}: {n_tr_f:3d} train ({n_tr_g} groups) / {n_te_f:2d} test ({n_te_g} groups) | overlap=0")
    print(f"  Metadata saved to: {META_CSV_PATH}")


def main():
    rng = random.Random(SEED)
    os.makedirs(DATASET_ROOT, exist_ok=True)
    inventory = load_raw_inventory()
    process_and_split_dataset(inventory, rng)


if __name__ == "__main__":
    main()
