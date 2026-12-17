import csv
import io
import json
import os
import random
import re
import struct
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import soundfile as sf
from scipy.io import wavfile
from scipy.signal import resample_poly

# ==============================================================================
# Autonomous Real-Audio Fetcher & Technical Validator for TinyML (ESP32-S3)
# ==============================================================================
SEED = 42
TARGET_SR = 16000
MIN_DURATION_S = 1.0
MIN_RMS = 0.005
MAX_CLIP_FRACTION = 0.25
MAX_DOWNLOAD_BYTES = 20 * 1024 * 1024  # 20 MB cap per external audio file

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_ROOT = os.path.join(BASE_DIR, "dataset_tinyml")
RAW_DIR = os.path.join(DATASET_ROOT, "raw_downloads")
EXTRA_MANIFEST_PATH = os.path.join(DATASET_ROOT, "extra_sources_manifest.json")
SOURCES_LOG_PATH = os.path.join(BASE_DIR, "dataset_sources_log.md")

ESC50_CSV_URL = "https://raw.githubusercontent.com/karolpiczak/ESC-50/master/meta/esc50.csv"
ESC50_AUDIO_BASE = "https://github.com/karolpiczak/ESC-50/raw/master/audio"
FSD50K_BASE = "https://huggingface.co/datasets/Fhrozen/FSD50k/resolve/main"
FSDD_API_URL = "https://api.github.com/repos/Jakobovski/free-spoken-digit-dataset/contents/recordings"
FSDD_RAW_BASE = "https://raw.githubusercontent.com/Jakobovski/free-spoken-digit-dataset/master/recordings"
WIKIMEDIA_API_URL = "https://commons.wikimedia.org/w/api.php"

DEFAULT_HEADERS = {
    "User-Agent": "IoT-TinyML-DormSafety/1.1 (Academic Research; https://github.com/)",
    "Accept": "*/*",
}
WIKI_HEADERS = {
    "User-Agent": "IoTTinyMLDormSafetyBot/1.0 (https://commons.wikimedia.org; educational-tinyml-project) python-urllib/3",
    "Accept": "application/json",
}


def fetch_bytes(url: str, timeout: int = 25, retries: int = 3, headers: dict = None, max_bytes: int = MAX_DOWNLOAD_BYTES) -> bytes:
    """Download bytes from a URL with retry backoff and size cap."""
    hdrs = headers or DEFAULT_HEADERS
    last_err = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers=hdrs)
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                cl = resp.headers.get("Content-Length")
                if cl and int(cl) > max_bytes:
                    raise ValueError(f"File too large ({int(cl)} bytes > {max_bytes})")
                data = resp.read(max_bytes + 1)
                if len(data) > max_bytes:
                    raise ValueError(f"Downloaded bytes exceeded cap ({max_bytes})")
                return data
        except urllib.error.HTTPError as exc:
            last_err = exc
            if exc.code in (403, 404, 410):
                raise RuntimeError(f"HTTP {exc.code} for {url}")
            time.sleep(0.8 * (attempt + 1))
        except Exception as exc:
            last_err = exc
            time.sleep(0.8 * (attempt + 1))
    raise RuntimeError(f"Failed to fetch {url}: {last_err}")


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


def decode_audio_bytes(raw_bytes: bytes):
    """Decode WAV/OGG/FLAC bytes to (sr, float32 mono in [-1, 1]) using soundfile with wavfile fallback."""
    try:
        audio, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32", always_2d=False)
    except Exception:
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
    audio = np.nan_to_num(audio.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    return int(sr), audio


def resample_to_16k(audio: np.ndarray, orig_sr: int) -> np.ndarray:
    """Resample audio signal to 16,000 Hz using polyphase filtering."""
    if orig_sr == TARGET_SR:
        return audio.astype(np.float32)
    gcd = int(np.gcd(orig_sr, TARGET_SR))
    up = TARGET_SR // gcd
    down = orig_sr // gcd
    return resample_poly(audio, up, down).astype(np.float32)


def validate_audio_technical(audio: np.ndarray, sr: int, min_duration_s: float = MIN_DURATION_S):
    """Verify duration, non-silence RMS, and absence of full-clipping."""
    if sr <= 0 or len(audio) == 0:
        return False, "empty_or_invalid_sr"
    dur = len(audio) / float(sr)
    if dur < min_duration_s:
        return False, f"too_short ({dur:.2f}s < {min_duration_s}s)"
    rms = float(np.sqrt(np.mean(audio ** 2)))
    if rms < MIN_RMS:
        return False, f"silent_rms ({rms:.5f} < {MIN_RMS})"
    peak = float(np.max(np.abs(audio)))
    if peak <= 1e-5:
        return False, "zero_peak"
    clip_frac = float(np.mean(np.abs(audio) >= 0.99))
    if clip_frac >= MAX_CLIP_FRACTION:
        return False, f"full_clipping ({clip_frac:.2%})"
    return True, f"ok (dur={dur:.2f}s, rms={rms:.4f}, clip={clip_frac:.2%})"


def save_wav_16k_mono(filepath: str, audio: np.ndarray, sr: int) -> str:
    """Resample to 16 kHz Mono PCM16 and write WAV file, returning path."""
    audio_16k = resample_to_16k(audio, sr)
    peak = float(np.max(np.abs(audio_16k))) if len(audio_16k) else 0.0
    if peak > 1.0:
        audio_16k = audio_16k / peak
    pcm16 = (np.clip(audio_16k, -0.9999, 0.9999) * 32767.0).astype(np.int16)
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    sf.write(filepath, pcm16, TARGET_SR, subtype="PCM_16", format="WAV")
    return filepath


def verify_written_wav_or_delete(filepath: str) -> bool:
    """Re-open saved WAV with soundfile to verify integrity; delete immediately if invalid."""
    try:
        audio, sr = sf.read(filepath, dtype="float32")
        if audio.ndim > 1:
            audio = np.mean(audio, axis=1)
        ok, _ = validate_audio_technical(audio, sr, min_duration_s=MIN_DURATION_S)
        if not ok:
            if os.path.exists(filepath):
                os.remove(filepath)
            return False
        return True
    except Exception:
        if os.path.exists(filepath):
            os.remove(filepath)
        return False


def get_existing_raw_files():
    """Return existing filenames per class in raw_downloads/."""
    existing = {}
    for cls in ["smoke_alarm", "gas_hissing", "normal"]:
        d = os.path.join(RAW_DIR, cls)
        os.makedirs(d, exist_ok=True)
        existing[cls] = set(os.listdir(d))
    return existing


# ------------------------------------------------------------------------------
# 1. Real Speech for `normal` from Jakobovski/free-spoken-digit-dataset (FSDD)
# ------------------------------------------------------------------------------
def fetch_fsdd_speech(rng: random.Random, existing_normal: set, target_files: int = 30):
    """Download disjoint FSDD spoken utterances and concatenate into 2.0-3.0s speech files."""
    print(f"\n[Phase 1.1] Fetching real human speech from FSDD (target: {target_files} files of 2.0-3.0s)...")
    already = [fn for fn in existing_normal if fn.startswith("FSDD_speech_") and fn.endswith(".wav")]
    if len(already) >= target_files:
        print(f"  -> Already have {len(already)} FSDD_speech files, skipping download.")
        return []

    speakers = ["jackson", "nicolas", "theo", "yweweler", "george", "lucas"]
    candidate_names = []
    try:
        listing = json.loads(fetch_bytes(FSDD_API_URL, timeout=15, retries=2).decode("utf-8"))
        candidate_names = [item["name"] for item in listing if item["name"].endswith(".wav")]
        print(f"  -> FSDD GitHub API listed {len(candidate_names)} recordings.")
    except Exception as exc:
        print(f"  -> GitHub API listing unavailable ({exc}), building deterministic candidate pool...")
        for spk in speakers:
            for digit in range(10):
                for idx in range(50):
                    candidate_names.append(f"{digit}_{spk}_{idx}.wav")

    # Organize strictly by speaker so we sample diverse speakers evenly with zero reuse
    by_spk = defaultdict(list)
    for fn in candidate_names:
        parts = fn[:-4].split("_")
        if len(parts) >= 3:
            by_spk[parts[1]].append(fn)
    for spk in by_spk:
        rng.shuffle(by_spk[spk])

    # Build ~30 pools (each needs ~4-6 short utterances to reach 2.0-3.0s)
    needed_files = target_files - len(already)
    # Prepare download queue of unique utterances across speakers
    utterance_queue = []
    per_spk_take = max(45, (needed_files * 8) // max(1, len(by_spk)) + 8)
    for spk in sorted(by_spk.keys()):
        for fn in by_spk[spk][:per_spk_take]:
            utterance_queue.append((spk, fn))

    downloaded_utts = defaultdict(list)

    def _dl_utt(args):
        spk, fn = args
        url = f"{FSDD_RAW_BASE}/{fn}"
        raw = fetch_bytes(url, timeout=15, retries=2)
        sr, audio = decode_audio_bytes(raw)
        audio_16k = resample_to_16k(audio, sr)
        rms = float(np.sqrt(np.mean(audio_16k ** 2)))
        if len(audio_16k) < int(0.15 * TARGET_SR) or rms < 0.005:
            return None
        return spk, fn, audio_16k

    with ThreadPoolExecutor(max_workers=12) as pool:
        futs = [pool.submit(_dl_utt, item) for item in utterance_queue]
        for fut in as_completed(futs):
            try:
                res = fut.result()
                if res is not None:
                    spk, fn, wav_16k = res
                    downloaded_utts[spk].append((fn, wav_16k))
            except Exception:
                pass

    total_utts = sum(len(v) for v in downloaded_utts.values())
    print(f"  -> Downloaded {total_utts} valid disjoint FSDD utterances across {len(downloaded_utts)} speakers.")

    # Concatenate disjoint utterances per speaker into 2.0-3.0s clips
    spk_cursors = {spk: 0 for spk in downloaded_utts}
    spk_list = sorted(downloaded_utts.keys())
    created_meta = []
    out_idx = len(already)
    attempts = 0
    while len(created_meta) < needed_files and attempts < 200:
        spk = spk_list[attempts % len(spk_list)]
        attempts += 1
        pool_utts = downloaded_utts[spk]
        cur = spk_cursors[spk]
        if cur + 2 > len(pool_utts):
            continue

        pieces = []
        used_fns = []
        cur_samples = 0
        # Target 2.0 - 3.0s (32,000 - 48,000 samples) using strictly disjoint real utterances
        while cur < len(pool_utts) and cur_samples < int(2.15 * TARGET_SR):
            fn, wav_16k = pool_utts[cur]
            cur += 1
            if cur_samples + len(wav_16k) > int(3.05 * TARGET_SR) and cur_samples >= int(2.0 * TARGET_SR):
                break
            pieces.append(wav_16k)
            used_utts = used_fns.append(fn)
            cur_samples += len(wav_16k)
            if cur_samples < int(2.6 * TARGET_SR):
                gap_len = int(rng.uniform(0.08, 0.20) * TARGET_SR)
                pieces.append(np.zeros(gap_len, dtype=np.float32))
                cur_samples += gap_len

        spk_cursors[spk] = cur
        if not pieces:
            continue
        combined = np.concatenate(pieces)
        if len(combined) > int(3.0 * TARGET_SR):
            combined = combined[: int(3.0 * TARGET_SR)]

        ok, msg = validate_audio_technical(combined, TARGET_SR, min_duration_s=1.8)
        if not ok:
            continue

        out_name = f"FSDD_speech_{spk}_{out_idx:02d}.wav"
        out_path = os.path.join(RAW_DIR, "normal", out_name)
        save_wav_16k_mono(out_path, combined, TARGET_SR)
        if verify_written_wav_or_delete(out_path):
            out_idx += 1
            created_meta.append({
                "filename": out_name,
                "class": "normal",
                "source_dataset": "FSDD",
                "original_filename": "+".join(used_fns),
                "title": f"FSDD real speech ({spk}, {len(used_fns)} utterances)",
                "labels": "human_speech",
                "license": "CC-BY-SA-4.0 (Jakobovski/FSDD)",
                "url": "https://github.com/Jakobovski/free-spoken-digit-dataset",
            })

    print(f"  -> Created {len(created_meta)} valid FSDD speech files in raw_downloads/normal/.")
    return created_meta


# ------------------------------------------------------------------------------
# 2. Extra ESC-50 Files for `normal` (~30) and `smoke_alarm` (~20)
# ------------------------------------------------------------------------------
def fetch_esc50_extra(rng: random.Random, existing_files: dict, esc_rows: list):
    """Download non-duplicate ESC-50 clips for normal (kitchen/dorm) and smoke_alarm balance."""
    print("\n[Phase 1.2] Fetching additional non-duplicate clips from ESC-50...")

    # Track already used Freesound source IDs in raw_downloads so we don't pick same-recording siblings unless needed
    used_fs_ids = set()
    for cls, fnames in existing_files.items():
        for fn in fnames:
            if fn.startswith("ESC-50_"):
                parts = fn[len("ESC-50_"):].split("-")
                if len(parts) >= 2:
                    used_fs_ids.add(parts[1])

    normal_quotas = {
        "laughing": 5,
        "clock_tick": 5,
        "pouring_water": 4,
        "crackling_fire": 4,
        "water_drops": 3,
        "footsteps": 3,
        "coughing": 3,
        "washing_machine": 3,
        "vacuum_cleaner": 3,
    }

    # Check how many non-FSDD ESC-50 clips exist vs target (~45 existing + ~30 extra = ~75 ESC-50 normal)
    existing_esc_normal = sum(1 for f in existing_files["normal"] if f.startswith("ESC-50_"))
    existing_esc_smoke = sum(1 for f in existing_files["smoke_alarm"] if f.startswith("ESC-50_"))

    tasks = []
    if existing_esc_normal < 72:
        for cat, quota in normal_quotas.items():
            cands = [
                r for r in esc_rows
                if r["category"] == cat and f"ESC-50_{r['filename']}" not in existing_files["normal"]
            ]
            # Prefer unseen Freesound src_file IDs first
            unseen = [r for r in cands if r["src_file"] not in used_fs_ids]
            seen = [r for r in cands if r["src_file"] in used_fs_ids]
            rng.shuffle(unseen)
            rng.shuffle(seen)
            picked = []
            picked_src = set()
            for r in unseen + seen:
                if len(picked) >= quota:
                    break
                if r["src_file"] in picked_src and len(unseen) > len(picked):
                    continue
                picked.append(r)
                picked_src.add(r["src_file"])
                used_fs_ids.add(r["src_file"])
            for r in picked:
                tasks.append(("normal", r))

    # Balance smoke_alarm (currently 58 total -> aim +20 ESC-50 siren/clock_alarm -> ~78 total)
    if len(existing_files["smoke_alarm"]) < 76:
        need_smoke = 78 - len(existing_files["smoke_alarm"])
        for cat, quota in [("siren", need_smoke // 2 + 2), ("clock_alarm", need_smoke // 2 + 2)]:
            cands = [
                r for r in esc_rows
                if r["category"] == cat and f"ESC-50_{r['filename']}" not in existing_files["smoke_alarm"]
            ]
            unseen = [r for r in cands if r["src_file"] not in used_fs_ids]
            seen = [r for r in cands if r["src_file"] in used_fs_ids]
            rng.shuffle(unseen)
            rng.shuffle(seen)
            picked = (unseen + seen)[:quota]
            for r in picked:
                tasks.append(("smoke_alarm", r))

    def _dl_esc(task):
        cls, r = task
        out_name = f"ESC-50_{r['filename']}"
        out_path = os.path.join(RAW_DIR, cls, out_name)
        url = f"{ESC50_AUDIO_BASE}/{r['filename']}"
        raw = fetch_bytes(url, timeout=20, retries=3)
        sr, audio = decode_audio_bytes(raw)
        ok, msg = validate_audio_technical(audio, sr, min_duration_s=MIN_DURATION_S)
        if not ok:
            return None
        save_wav_16k_mono(out_path, audio, sr)
        if not verify_written_wav_or_delete(out_path):
            return None
        return {
            "filename": out_name,
            "class": cls,
            "source_dataset": "ESC-50",
            "original_filename": r["filename"],
            "title": f"ESC50_{r['category']}_{r['filename']}",
            "labels": r["category"],
            "license": "CC-BY-NC-3.0 (ESC-50)",
            "url": url,
        }

    added = []
    with ThreadPoolExecutor(max_workers=10) as pool:
        futs = [pool.submit(_dl_esc, t) for t in tasks]
        for fut in as_completed(futs):
            try:
                res = fut.result()
                if res:
                    added.append(res)
            except Exception:
                pass

    cnt_cls = Counter(x["class"] for x in added)
    print(f"  -> ESC-50 extra added: {dict(cnt_cls)}")
    return added


# ------------------------------------------------------------------------------
# 3. Wikimedia Commons + FSD50K Fallback for `gas_hissing` (~25 new files)
# ------------------------------------------------------------------------------
def fetch_wikimedia_gas_hissing(existing_gas: set, target_count: int = 25):
    """Query Wikimedia Commons API for real pressurized gas/steam/air hiss recordings."""
    print(f"\n[Phase 1.3a] Querying Wikimedia Commons API for gas/steam/air hissing (target up to {target_count})...")
    queries = ["steam hiss", "compressed air", "air leak", "pressure release", "kettle steam"]
    bad_title_words = [
        "train", "locomotive", "horn", "whistle", "music", "song", "speech",
        "snake", "cat", "dragon", "cricket", "bird", "thunder", "rain", "ocean",
    ]

    candidates = {}
    for q in queries:
        params = urllib.parse.urlencode({
            "action": "query",
            "generator": "search",
            "gsrsearch": f"{q} filetype:audio",
            "gsrnamespace": "6",
            "gsrlimit": "25",
            "prop": "imageinfo",
            "iiprop": "url|mime|size|extmetadata",
            "format": "json",
        })
        api_url = f"{WIKIMEDIA_API_URL}?{params}"
        try:
            payload = json.loads(fetch_bytes(api_url, timeout=15, retries=2, headers=WIKI_HEADERS).decode("utf-8"))
        except Exception as exc:
            print(f"  [WARN] Wikimedia query '{q}' failed: {exc}")
            continue

        pages = payload.get("query", {}).get("pages", {})
        for page_id, page in pages.items():
            title = page.get("title", "")
            low_title = title.lower()
            if any(bw in low_title for bw in bad_title_words):
                continue
            ii_list = page.get("imageinfo", [])
            if not ii_list:
                continue
            ii = ii_list[0]
            mime = ii.get("mime", "").lower()
            url = ii.get("url", "")
            size = int(ii.get("size", 0))
            if size == 0 or size > MAX_DOWNLOAD_BYTES:
                continue
            if not (any(m in mime for m in ["wav", "ogg", "flac"]) or url.lower().endswith((".wav", ".ogg", ".oga", ".flac"))):
                continue
            extmeta = ii.get("extmetadata", {})
            lic = extmeta.get("LicenseShortName", {}).get("value", "Wikimedia-CC")
            desc_url = ii.get("descriptionurl", url)
            safe_slug = re.sub(r"[^A-Za-z0-9_]+", "_", title.replace("File:", "").rsplit(".", 1)[0]).strip("_")[:48]
            out_name = f"Wikimedia_{page_id}_{safe_slug}.wav"
            if out_name in existing_gas:
                continue
            candidates[page_id] = {
                "out_name": out_name,
                "title": title,
                "url": url,
                "desc_url": desc_url,
                "license": lic,
                "query": q,
            }

    print(f"  -> Found {len(candidates)} candidate Wikimedia audio URLs.")
    added = []
    for page_id, item in list(candidates.items()):
        if len(added) >= target_count:
            break
        try:
            raw = fetch_bytes(item["url"], timeout=20, retries=2, headers=WIKI_HEADERS)
            sr, audio = decode_audio_bytes(raw)
            ok, msg = validate_audio_technical(audio, sr, min_duration_s=MIN_DURATION_S)
            if not ok:
                print(f"  [DROP Wikimedia] {item['title']}: {msg}")
                continue
            # Trim extremely long Wikimedia clips to first 12s while keeping 100% real recording
            if len(audio) > 12 * sr:
                audio = audio[: 12 * sr]
            out_path = os.path.join(RAW_DIR, "gas_hissing", item["out_name"])
            save_wav_16k_mono(out_path, audio, sr)
            if verify_written_wav_or_delete(out_path):
                added.append({
                    "filename": item["out_name"],
                    "class": "gas_hissing",
                    "source_dataset": "Wikimedia-Commons",
                    "original_filename": item["title"],
                    "title": item["title"],
                    "labels": f"wikimedia:{item['query']}",
                    "license": f"{item['license']} (Wikimedia Commons)",
                    "url": item["desc_url"],
                })
                print(f"  [OK Wikimedia] {item['out_name']} ({msg}, lic={item['license']})")
        except Exception as exc:
            print(f"  [WARN Wikimedia] {item['title']}: {exc}")

    print(f"  -> Wikimedia valid gas_hissing files added: {len(added)}")
    return added


def fetch_fsd50k_gas_fallback(existing_gas: set, needed: int):
    """Fallback: fetch additional non-duplicate Hiss/Steam/Air clips from FSD50K (dev+eval)."""
    if needed <= 0:
        return []
    print(f"\n[Phase 1.3b] Fetching {needed} additional non-duplicate gas/steam hiss clips from FSD50K...")
    eval_csv = fetch_bytes(f"{FSD50K_BASE}/labels/eval.csv", max_bytes=50 * 1024 * 1024).decode("utf-8")
    eval_rows = list(csv.DictReader(io.StringIO(eval_csv)))
    eval_info = json.loads(fetch_bytes(f"{FSD50K_BASE}/metadata/eval_clips_info_FSD50K.json", max_bytes=50 * 1024 * 1024).decode("utf-8"))

    dev_csv = fetch_bytes(f"{FSD50K_BASE}/labels/dev.csv", max_bytes=50 * 1024 * 1024).decode("utf-8")
    dev_rows = list(csv.DictReader(io.StringIO(dev_csv)))
    dev_info = json.loads(fetch_bytes(f"{FSD50K_BASE}/metadata/dev_clips_info_FSD50K.json", max_bytes=50 * 1024 * 1024).decode("utf-8"))

    bad_labels = {
        "Animal", "Snake", "Cat", "Fowl", "Speech", "Human_voice", "Music",
        "Train", "Subway_and_metro_and_underground", "Rail_transport", "Vehicle",
        "Car", "Truck", "Respiratory_sounds", "Breathing", "Cough", "Applause",
        "Singing", "Laughter", "Dog", "Bird", "Alarm", "Siren", "Boiling",
        "Frying_(food)", "Crowd", "Human_group_actions", "Tick", "Clock",
        "Door", "Chirp_and_tweet", "Dishes_and_pots_and_pans", "Explosion",
        "Crackle", "Toilet_flush", "Pour", "Trickle_and_dribble",
        "Water_tap_and_faucet", "Splash_and_splatter", "Rain", "Thunder",
        "Ocean", "Waterfall", "Wind",
        "Fire", "Water", "Liquid", "Engine", "Sink_(filling_or_washing)",
        "Motor_vehicle_(road)", "Accelerating_and_revving_and_vroom",
    }
    bad_words = [
        "snake", "serpent", "creature", "cat ", "kitten", "monster", "vocal", "mouth",
        "goose", "cockroach", "insect", "bong", "whisper", "sigh", "breathing", "cough",
        "dragon", "reptile", "lizard", "vhs", "tape hiss", "vinyl", "amp hiss", "mic hiss",
        "noise floor", "synth", "oscillator", "guitar", "train", "locomotive",
        "boiling", "hot plate", "hotplate", "scifi", "sci-fi", "elevator",
        "expletive", "frying", "bacon", "fireplace", "match", "mud", "whoosh",
        "chug", "cola", "kola", "soda", "beverage", "latte", "coffee", "bottle",
        "fizzy", "carbonation", "coke", "pepsi", "pan", "sizzle", "sizzling",
        "toilet", "flush", "splash", "wave", "velociraptor", "hush", "ssh",
        "firecracker", "stratenveger",
    ]
    good_words = [
        "gas", "steam", "air", "pressure", "valve", "leak", "stove", "burner",
        "spray", "aerosol", "vapor", "compressed", "pipe", "nozzle",
        "kettle", "boiler", "pneumatic", "tire", "inflate", "deflate", "co2", "tank",
        "extinguisher", "blowtorch", "torch", "exhaust", "blower",
    ]

    candidates = []
    for split_name, rows, info in [("eval", eval_rows, eval_info), ("dev", dev_rows, dev_info)]:
        for r in rows:
            fid = r["fname"]
            out_name = f"FSD50K-{split_name}_{fid}.wav"
            if out_name in existing_gas:
                continue
            labels = r["labels"]
            lset = set(labels.split(","))
            if not (lset & {"Hiss", "Steam", "Spray"}) or (lset & bad_labels):
                continue
            meta = info.get(str(fid), {})
            text = f"{meta.get('title', '')} {' '.join(meta.get('tags', []))} {meta.get('description', '')}".lower()
            if any(bw in text for bw in bad_words):
                continue
            if any(gw in text for gw in good_words) or ("Steam" in lset) or ("Spray" in lset):
                score = sum(3 if w in text else 0 for w in ["gas", "leak", "valve", "steam", "pressure", "compressed", "air", "spray", "aerosol", "pneumatic", "extinguisher", "stove"])
                if "Steam" in lset or "Spray" in lset:
                    score += 2
                if lset == {"Hiss"} or "Mechanisms" in lset:
                    score += 1
                candidates.append((score, split_name, fid, out_name, labels, meta))

    candidates.sort(key=lambda x: (-x[0], int(x[2])))
    print(f"  -> Found {len(candidates)} non-duplicate FSD50K Hiss/Steam candidates.")

    added = []
    for _, split_name, fid, out_name, labels, meta in candidates:
        if len(added) >= needed:
            break
        url = f"{FSD50K_BASE}/clips/{split_name}/{fid}.wav"
        try:
            raw = fetch_bytes(url, timeout=20, retries=2)
            sr, audio = decode_audio_bytes(raw)
            ok, msg = validate_audio_technical(audio, sr, min_duration_s=MIN_DURATION_S)
            if not ok:
                continue
            out_path = os.path.join(RAW_DIR, "gas_hissing", out_name)
            save_wav_16k_mono(out_path, audio, sr)
            if verify_written_wav_or_delete(out_path):
                added.append({
                    "filename": out_name,
                    "class": "gas_hissing",
                    "source_dataset": f"FSD50K-{split_name}",
                    "original_filename": f"{fid}.wav",
                    "title": meta.get("title", f"FSD50K_{fid}"),
                    "labels": labels,
                    "license": meta.get("license", "Creative Commons (FSD50K)"),
                    "url": url,
                })
        except Exception:
            pass

    print(f"  -> FSD50K fallback added {len(added)} valid gas_hissing files.")
    return added


# ------------------------------------------------------------------------------
# 3b. Ingest Browser Downloads + Purge Contaminated Gas + Kitchen Hard Negatives
# ------------------------------------------------------------------------------
def ingest_browser_downloads(existing_files: dict):
    """Scan browser_sandbox for any downloaded audio files and import valid 16kHz WAVs."""
    sandbox_dir = r"C:\Users\lamsu\.gemini\antigravity\brain\13eb005d-04d5-470f-a06d-e157411fe081\browser_sandbox"
    if not os.path.isdir(sandbox_dir):
        return []
    added = []
    for root, _, files in os.walk(sandbox_dir):
        for fn in sorted(files):
            low = fn.lower()
            if not low.endswith((".ogg", ".oga", ".wav", ".flac")):
                continue
            fp = os.path.join(root, fn)
            if any(k in low for k in ["fry", "boil", "water", "fan", "dish", "sink", "saut", "cook", "pan"]):
                cls = "normal"
            elif any(k in low for k in ["air", "steam", "gas", "hiss", "pressure", "valve"]):
                cls = "gas_hissing"
            else:
                continue
            slug = re.sub(r"[^A-Za-z0-9_]+", "_", fn.rsplit(".", 1)[0]).strip("_")[:48]
            out_name = f"BrowserWiki_{slug}.wav"
            if out_name in existing_files.get(cls, set()):
                continue
            try:
                with open(fp, "rb") as f:
                    raw = f.read()
                sr, audio = decode_audio_bytes(raw)
                ok, msg = validate_audio_technical(audio, sr, min_duration_s=MIN_DURATION_S)
                if not ok:
                    continue
                if len(audio) > 15 * sr:
                    audio = audio[: 15 * sr]
                out_path = os.path.join(RAW_DIR, cls, out_name)
                save_wav_16k_mono(out_path, audio, sr)
                if verify_written_wav_or_delete(out_path):
                    existing_files[cls].add(out_name)
                    added.append({
                        "filename": out_name,
                        "class": cls,
                        "source_dataset": "Wikimedia-Commons",
                        "original_filename": fn,
                        "title": fn,
                        "labels": "kitchen_hard_neg" if cls == "normal" else "pressurized_hiss",
                        "license": "Wikimedia Commons Open License",
                        "url": "https://commons.wikimedia.org",
                    })
                    print(f"  [OK Browser] {out_name} -> {cls} ({msg})")
            except Exception as exc:
                print(f"  [WARN Browser] {fn}: {exc}")
    return added


def purge_contaminated_gas_files(prev_manifest: list):
    """Remove FSD50K gas_hissing clips co-labeled with Fire/Water/Liquid/Engine/Cooking."""
    print("\n[Phase 1.3c] Auditing gas_hissing for Fire/Water/Liquid/Engine contamination...")
    contaminants = {
        "Fire", "Water", "Liquid", "Engine", "Splash_and_splatter",
        "Pour", "Trickle_and_dribble", "Boiling", "Frying_(food)", "Rain",
    }
    manifest_labels = {
        row["filename"]: set(str(row.get("labels", "")).replace(" ", "").split(","))
        for row in prev_manifest
        if row.get("class") == "gas_hissing"
    }
    # Load official FSD50K labels if needed
    fsd_labels = {}
    for split_name in ("dev", "eval"):
        try:
            csv_txt = fetch_bytes(f"{FSD50K_BASE}/labels/{split_name}.csv", max_bytes=50 * 1024 * 1024).decode("utf-8")
            for r in csv.DictReader(io.StringIO(csv_txt)):
                fsd_labels[f"FSD50K-{split_name}_{r['fname']}.wav"] = set(r["labels"].split(","))
        except Exception as exc:
            print(f"  [WARN] Could not fetch FSD50K {split_name}.csv for purge: {exc}")

    gas_dir = os.path.join(RAW_DIR, "gas_hissing")
    removed_files = set()
    for fn in sorted(os.listdir(gas_dir)):
        if not fn.startswith("FSD50K-"):
            continue
        lset = fsd_labels.get(fn) or manifest_labels.get(fn) or set()
        if lset & contaminants:
            fp = os.path.join(gas_dir, fn)
            if os.path.exists(fp):
                os.remove(fp)
                removed_files.add(fn)
                print(f"  [PURGED] {fn} (labels={sorted(lset)})")
    print(f"  -> Purged {len(removed_files)} contaminated gas_hissing files.")
    return removed_files


def fetch_wikimedia_kitchen_normal(existing_normal: set, target_count: int = 10):
    """Fetch real kitchen/cooking/water/fan recordings from Wikimedia Commons (including browser-located files)."""
    print(f"\n[Phase 1.3d] Fetching Wikimedia Commons kitchen hard negatives (up to {target_count})...")
    explicit_titles = [
        "File:Frying_fries_going_in_and_out_of_oil.ogg",
        "File:Sauteing_leeks.ogg",
    ]
    candidates = {}

    # 1) Query explicit browser-identified files via imageinfo
    try:
        params = urllib.parse.urlencode({
            "action": "query",
            "titles": "|".join(explicit_titles),
            "prop": "imageinfo",
            "iiprop": "url|mime|size|extmetadata",
            "format": "json",
        })
        payload = json.loads(fetch_bytes(f"{WIKIMEDIA_API_URL}?{params}", timeout=15, retries=2, headers=WIKI_HEADERS).decode("utf-8"))
        for page_id, page in payload.get("query", {}).get("pages", {}).items():
            title = page.get("title", "")
            ii_list = page.get("imageinfo", [])
            if not ii_list:
                continue
            ii = ii_list[0]
            url = ii.get("url", "")
            size = int(ii.get("size", 0))
            if size == 0 or size > MAX_DOWNLOAD_BYTES:
                continue
            extmeta = ii.get("extmetadata", {})
            lic = extmeta.get("LicenseShortName", {}).get("value", "Wikimedia-CC")
            safe_slug = re.sub(r"[^A-Za-z0-9_]+", "_", title.replace("File:", "").rsplit(".", 1)[0]).strip("_")[:48]
            out_name = f"Wikimedia_{page_id}_{safe_slug}.wav"
            if out_name not in existing_normal:
                candidates[page_id] = {
                    "out_name": out_name,
                    "title": title,
                    "url": url,
                    "desc_url": ii.get("descriptionurl", url),
                    "license": lic,
                    "label": "kitchen_cooking",
                }
    except Exception as exc:
        print(f"  [WARN] Explicit Wikimedia query failed: {exc}")

    # 2) Search Wikimedia Commons for cooking/water/fan audio
    queries = [
        ("frying", "Frying_(food)"),
        ("boiling water", "Boiling"),
        ("water faucet", "Water_tap_and_faucet"),
        ("electric fan", "Mechanical_fan"),
    ]
    bad_words = ["music", "song", "speech", "train", "locomotive", "siren", "alarm", "steam engine", "whale"]
    for q, lbl in queries:
        params = urllib.parse.urlencode({
            "action": "query",
            "generator": "search",
            "gsrsearch": f"{q} filetype:audio",
            "gsrnamespace": "6",
            "gsrlimit": "15",
            "prop": "imageinfo",
            "iiprop": "url|mime|size|extmetadata",
            "format": "json",
        })
        try:
            payload = json.loads(fetch_bytes(f"{WIKIMEDIA_API_URL}?{params}", timeout=15, retries=2, headers=WIKI_HEADERS).decode("utf-8"))
            for page_id, page in payload.get("query", {}).get("pages", {}).items():
                title = page.get("title", "")
                if any(bw in title.lower() for bw in bad_words):
                    continue
                ii_list = page.get("imageinfo", [])
                if not ii_list:
                    continue
                ii = ii_list[0]
                mime = ii.get("mime", "").lower()
                url = ii.get("url", "")
                size = int(ii.get("size", 0))
                if size == 0 or size > MAX_DOWNLOAD_BYTES:
                    continue
                if not (any(m in mime for m in ["wav", "ogg", "flac"]) or url.lower().endswith((".wav", ".ogg", ".oga", ".flac"))):
                    continue
                extmeta = ii.get("extmetadata", {})
                lic = extmeta.get("LicenseShortName", {}).get("value", "Wikimedia-CC")
                safe_slug = re.sub(r"[^A-Za-z0-9_]+", "_", title.replace("File:", "").rsplit(".", 1)[0]).strip("_")[:48]
                out_name = f"Wikimedia_{page_id}_{safe_slug}.wav"
                if out_name in existing_normal or page_id in candidates:
                    continue
                candidates[page_id] = {
                    "out_name": out_name,
                    "title": title,
                    "url": url,
                    "desc_url": ii.get("descriptionurl", url),
                    "license": lic,
                    "label": lbl,
                }
        except Exception as exc:
            print(f"  [WARN] Wikimedia kitchen query '{q}' failed: {exc}")

    added = []
    for page_id, item in candidates.items():
        if len(added) >= target_count:
            break
        try:
            raw = fetch_bytes(item["url"], timeout=20, retries=2, headers=WIKI_HEADERS)
            sr, audio = decode_audio_bytes(raw)
            ok, msg = validate_audio_technical(audio, sr, min_duration_s=MIN_DURATION_S)
            if not ok:
                continue
            if len(audio) > 12 * sr:
                audio = audio[: 12 * sr]
            out_path = os.path.join(RAW_DIR, "normal", item["out_name"])
            save_wav_16k_mono(out_path, audio, sr)
            if verify_written_wav_or_delete(out_path):
                existing_normal.add(item["out_name"])
                added.append({
                    "filename": item["out_name"],
                    "class": "normal",
                    "source_dataset": "Wikimedia-Commons",
                    "original_filename": item["title"],
                    "title": item["title"],
                    "labels": item["label"],
                    "license": f"{item['license']} (Wikimedia Commons)",
                    "url": item["desc_url"],
                })
                print(f"  [OK Wikimedia kitchen] {item['out_name']} ({msg})")
        except Exception as exc:
            print(f"  [WARN Wikimedia kitchen] {item['title']}: {exc}")
    print(f"  -> Wikimedia kitchen normal added: {len(added)}")
    return added


def fetch_fsd50k_kitchen_hard_negatives(existing_normal: set, target_new: int = 50):
    """Download real kitchen/cooking/water/fan hard-negative clips from FSD50K (dev+eval)."""
    print(f"\n[Phase 1.3e] Fetching up to {target_new} FSD50K kitchen/dorm hard negatives...")
    kitchen_labels = {
        "Frying_(food)", "Boiling", "Water_tap_and_faucet",
        "Sink_(filling_or_washing)", "Dishes_and_pots_and_pans",
        "Cutlery_and_silverware", "Mechanical_fan", "Air_conditioning",
    }
    exclude_labels = {
        "Alarm", "Siren", "Smoke_detector_and_smoke_alarm", "Fire_alarm",
        "Buzzer", "Beep_and_bleep", "Hiss", "Steam", "Spray",
        "Speech", "Music", "Singing",
    }

    candidates = []
    for split_name in ("eval", "dev"):
        try:
            csv_txt = fetch_bytes(f"{FSD50K_BASE}/labels/{split_name}.csv", max_bytes=50 * 1024 * 1024).decode("utf-8")
            rows = list(csv.DictReader(io.StringIO(csv_txt)))
            info = json.loads(fetch_bytes(f"{FSD50K_BASE}/metadata/{split_name}_clips_info_FSD50K.json", max_bytes=50 * 1024 * 1024).decode("utf-8"))
        except Exception as exc:
            print(f"  [WARN] FSD50K {split_name} fetch failed: {exc}")
            continue

        for r in rows:
            fid = r["fname"]
            out_name = f"FSD50K-{split_name}_{fid}.wav"
            if out_name in existing_normal:
                continue
            lset = set(r["labels"].split(","))
            if not (lset & kitchen_labels) or (lset & exclude_labels):
                continue
            meta = info.get(str(fid), {})
            priority = 2 if (lset & {"Frying_(food)", "Boiling", "Mechanical_fan", "Water_tap_and_faucet"}) else 1
            candidates.append((priority, split_name, fid, out_name, r["labels"], meta))

    candidates.sort(key=lambda x: (-x[0], 0 if x[1] == "dev" else 1, int(x[2])))
    print(f"  -> Found {len(candidates)} FSD50K kitchen hard-negative candidates.")

    added = []
    for _, split_name, fid, out_name, labels, meta in candidates:
        if len(added) >= target_new:
            break
        url = f"{FSD50K_BASE}/clips/{split_name}/{fid}.wav"
        try:
            raw = fetch_bytes(url, timeout=20, retries=2)
            sr, audio = decode_audio_bytes(raw)
            ok, msg = validate_audio_technical(audio, sr, min_duration_s=MIN_DURATION_S)
            if not ok:
                continue
            out_path = os.path.join(RAW_DIR, "normal", out_name)
            save_wav_16k_mono(out_path, audio, sr)
            if verify_written_wav_or_delete(out_path):
                existing_normal.add(out_name)
                added.append({
                    "filename": out_name,
                    "class": "normal",
                    "source_dataset": f"FSD50K-{split_name}",
                    "original_filename": f"{fid}.wav",
                    "title": meta.get("title", f"FSD50K_{fid}"),
                    "labels": labels,
                    "license": meta.get("license", "Creative Commons (FSD50K)"),
                    "url": url,
                })
        except Exception:
            pass
    print(f"  -> FSD50K kitchen hard negatives added: {len(added)}")
    return added


# ------------------------------------------------------------------------------
# 4. Technical Audit of All Raw Files + dataset_sources_log.md
# ------------------------------------------------------------------------------
def audit_all_raw_files():
    """Verify every WAV in raw_downloads/{cls} passes technical checks; delete corrupt/silent ones."""
    print("\n[Phase 1.4] Running technical quality audit on ALL raw_downloads/ files...")
    summary = {}
    for cls in ["smoke_alarm", "gas_hissing", "normal"]:
        d = os.path.join(RAW_DIR, cls)
        removed = 0
        kept = 0
        for fn in sorted(os.listdir(d)):
            fp = os.path.join(d, fn)
            if not fn.endswith(".wav"):
                os.remove(fp)
                removed += 1
                continue
            if os.path.getsize(fp) == 0:
                os.remove(fp)
                removed += 1
                continue
            if verify_written_wav_or_delete(fp):
                kept += 1
            else:
                removed += 1
        summary[cls] = {"kept": kept, "removed": removed}
        print(f"  -> raw_downloads/{cls:11s}: {kept} valid files (removed {removed} bad/short/silent)")
    return summary


def write_sources_log(audit_summary: dict, extra_manifest: list):
    """Write dataset_sources_log.md with full source counts and licenses for report section 3.5.1."""
    # Group current raw files by class and source prefix
    rows_by_cls_src = defaultdict(Counter)
    for cls in ["smoke_alarm", "gas_hissing", "normal"]:
        d = os.path.join(RAW_DIR, cls)
        for fn in sorted(os.listdir(d)):
            if fn.startswith("ESC-50_"):
                rows_by_cls_src[cls]["ESC-50"] += 1
            elif fn.startswith("FSD50K-dev_"):
                rows_by_cls_src[cls]["FSD50K-dev"] += 1
            elif fn.startswith("FSD50K-eval_"):
                rows_by_cls_src[cls]["FSD50K-eval"] += 1
            elif fn.startswith("FSDD_speech_"):
                rows_by_cls_src[cls]["FSDD (Speech)"] += 1
            elif fn.startswith("Wikimedia_"):
                rows_by_cls_src[cls]["Wikimedia Commons"] += 1
            else:
                rows_by_cls_src[cls]["Other"] += 1

    license_map = {
        "ESC-50": ("CC-BY-NC-3.0", "https://github.com/karolpiczak/ESC-50"),
        "FSD50K-dev": ("CC-BY-4.0 / CC0 (Freesound)", "https://huggingface.co/datasets/Fhrozen/FSD50k"),
        "FSD50K-eval": ("CC-BY-4.0 / CC0 (Freesound)", "https://huggingface.co/datasets/Fhrozen/FSD50k"),
        "FSDD (Speech)": ("CC-BY-SA-4.0", "https://github.com/Jakobovski/free-spoken-digit-dataset"),
        "Wikimedia Commons": ("CC0 / CC-BY / CC-BY-SA (per file)", "https://commons.wikimedia.org"),
    }

    lines = [
        "# Dataset Sources & License Log (Mục 3.5.1 - TinyML Audio)",
        "",
        "Tất cả dữ liệu trong `dataset_tinyml/raw_downloads/` đều là **âm thanh thu âm thật 100%** (không sử dụng âm thanh tổng hợp giả lập). Mọi file đều được kiểm duyệt kỹ thuật bằng `soundfile`: giải mã hợp lệ, thời lượng >= 1.0s, RMS >= 0.005, không clipping toàn đoạn.",
        "",
        "## 1. Bảng thống kê nguồn dữ liệu & bản quyền",
        "",
        "| Nhãn (Class) | Nguồn dữ liệu (Dataset) | Số file gốc hợp lệ | Mô tả âm thanh | License | Đường dẫn nguồn |",
        "| :--- | :--- | :---: | :--- | :--- | :--- |",
    ]

    desc_map = {
        ("smoke_alarm", "ESC-50"): "Còi báo động, chuông báo (`siren`, `clock_alarm`)",
        ("smoke_alarm", "FSD50K-dev"): "Còi báo cháy, còi báo khói, tín hiệu cảnh báo (`Alarm`, `Siren`)",
        ("smoke_alarm", "FSD50K-eval"): "Còi báo cháy, còi báo khói (`Alarm`, `Siren`)",
        ("gas_hissing", "FSD50K-dev"): "Tiếng xì khí nén, rò rỉ hơi/gas, van áp suất (`Hiss`, `Steam`)",
        ("gas_hissing", "FSD50K-eval"): "Tiếng xì khí, hơi nước áp suất (`Hiss`, `Steam`)",
        ("gas_hissing", "Wikimedia Commons"): "Âm thanh xì hơi/khí nén/ấm đun (`steam hiss`, `compressed air`, `air leak`)",
        ("normal", "ESC-50"): "Sinh hoạt bếp & phòng trọ (`pouring_water`, `crackling_fire`, `water_drops`, `footsteps`, `coughing`, `laughing`, `washing_machine`, `vacuum_cleaner`, `clock_tick`, `door_wood_knock`, `keyboard_typing`)",
        ("normal", "FSD50K-dev"): "Hard negatives nhà bếp (`Frying_(food)`, `Boiling`, `Dishes_and_pots_and_pans`, `Water_tap_and_faucet`, `Mechanical_fan`)",
        ("normal", "FSD50K-eval"): "Hard negatives nhà bếp (`Frying_(food)`, `Boiling`, `Dishes_and_pots_and_pans`, `Water_tap_and_faucet`)",
        ("normal", "Wikimedia Commons"): "Âm thanh nấu ăn, chiên xào, nước sôi, quạt máy thực tế",
        ("normal", "FSDD (Speech)"): "Giọng nói người thật ghép nối 2.0-3.0s từ cụm từ rời rạc (6 người nói)",
    }

    total_all = 0
    for cls in ["smoke_alarm", "gas_hissing", "normal"]:
        for src, cnt in sorted(rows_by_cls_src[cls].items()):
            lic, url = license_map.get(src, ("Open License", "-"))
            desc = desc_map.get((cls, src), src)
            lines.append(f"| `{cls}` | {src} | **{cnt}** | {desc} | {lic} | {url} |")
            total_all += cnt

    lines.extend([
        "",
        "## 2. Tổng hợp số lượng file gốc theo nhãn",
        "",
        "| Nhãn | Tổng số file gốc đạt chuẩn | File hỏng/rác bị loại |",
        "| :--- | :---: | :---: |",
    ])
    for cls in ["smoke_alarm", "gas_hissing", "normal"]:
        st = audit_summary[cls]
        lines.append(f"| `{cls}` | **{st['kept']}** | {st['removed']} |")
    lines.append(f"| **Tổng cộng** | **{total_all}** | **{sum(v['removed'] for v in audit_summary.values())}** |")

    if extra_manifest:
        lines.extend([
            "",
            "## 3. Chi tiết các file vừa tải bổ sung trong đợt nâng cấp",
            "",
            f"- Tổng số file mới hợp lệ được tải bổ sung: **{len(extra_manifest)}** file.",
            "",
            "| File lưu cục bộ | Nhãn | Nguồn | Nhãn gốc / Chủ đề | License |",
            "| :--- | :--- | :--- | :--- | :--- |",
        ])
        for item in sorted(extra_manifest, key=lambda x: (x["class"], x["source_dataset"], x["filename"])):
            lbl = str(item.get("labels", "")).replace("|", ",")
            lines.append(f"| `{item['filename']}` | `{item['class']}` | {item['source_dataset']} | {lbl} | {item['license']} |")

    with open(SOURCES_LOG_PATH, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"  -> Wrote source & license log to {SOURCES_LOG_PATH}")


def main():
    rng = random.Random(SEED)
    existing = get_existing_raw_files()
    print("Existing raw_downloads counts:", {k: len(v) for k, v in existing.items()})

    # Load existing extra manifest if present so log stays cumulative
    prev_manifest = []
    if os.path.exists(EXTRA_MANIFEST_PATH):
        try:
            with open(EXTRA_MANIFEST_PATH, "r", encoding="utf-8") as f:
                prev_manifest = json.load(f)
        except Exception:
            prev_manifest = []

    new_items = []
    # 0. Ingest any browser-downloaded audio & purge contaminated gas_hissing files
    new_items.extend(ingest_browser_downloads(existing))
    purged_gas = purge_contaminated_gas_files(prev_manifest)
    if purged_gas:
        prev_manifest = [x for x in prev_manifest if not (x.get("class") == "gas_hissing" and x.get("filename") in purged_gas)]

    # 1. Real human speech (~30 files)
    new_items.extend(fetch_fsdd_speech(rng, existing["normal"], target_files=30))

    # 2. ESC-50 metadata + extra normal (~30) & smoke_alarm balance (~20)
    esc_text = fetch_bytes(ESC50_CSV_URL, timeout=20, retries=3).decode("utf-8")
    esc_rows = list(csv.DictReader(io.StringIO(esc_text)))
    new_items.extend(fetch_esc50_extra(rng, existing, esc_rows))

    # 2b. Kitchen & dorm hard negatives for normal (Wikimedia Commons + FSD50K dev/eval)
    existing_normal = set(os.listdir(os.path.join(RAW_DIR, "normal")))
    new_items.extend(fetch_wikimedia_kitchen_normal(existing_normal, target_count=12))
    existing_fsd_normal = sum(1 for f in existing_normal if f.startswith("FSD50K-"))
    if existing_fsd_normal < 65:
        need_kitchen = 65 - existing_fsd_normal
        new_items.extend(fetch_fsd50k_kitchen_hard_negatives(existing_normal, target_new=need_kitchen))

    # 3. Gas hissing: Wikimedia Commons + clean FSD50K fallback (target >= 65 clean raw files)
    existing_gas = set(os.listdir(os.path.join(RAW_DIR, "gas_hissing")))
    target_total_gas = 65
    if len(existing_gas) < target_total_gas:
        need_gas = target_total_gas - len(existing_gas)
        wiki_added = fetch_wikimedia_gas_hissing(existing_gas, target_count=min(need_gas, 20))
        new_items.extend(wiki_added)

        existing_gas = set(os.listdir(os.path.join(RAW_DIR, "gas_hissing")))
        need_fallback = max(0, target_total_gas - len(existing_gas))
        if need_fallback > 0:
            new_items.extend(fetch_fsd50k_gas_fallback(existing_gas, needed=need_fallback))

    # Ensure existing FSDD_speech_* files on disk are also reflected in extra manifest
    for fn in sorted(os.listdir(os.path.join(RAW_DIR, "normal"))):
        if fn.startswith("FSDD_speech_") and fn.endswith(".wav"):
            parts = fn.split("_")
            spk = parts[2] if len(parts) >= 4 else "speaker"
            new_items.append({
                "filename": fn,
                "class": "normal",
                "source_dataset": "FSDD",
                "original_filename": fn,
                "title": f"FSDD real speech ({spk})",
                "labels": "human_speech",
                "license": "CC-BY-SA-4.0 (Jakobovski/FSDD)",
                "url": "https://github.com/Jakobovski/free-spoken-digit-dataset",
            })

    # Merge manifest (dedup by class + filename)
    merged = {(x["class"], x["filename"]): x for x in prev_manifest}
    for x in new_items:
        merged[(x["class"], x["filename"])] = x
    final_manifest = list(merged.values())
    with open(EXTRA_MANIFEST_PATH, "w", encoding="utf-8") as f:
        json.dump(final_manifest, f, indent=2, ensure_ascii=False)

    # 4. Technical audit across all raw files + write dataset_sources_log.md
    audit_summary = audit_all_raw_files()
    write_sources_log(audit_summary, final_manifest)


if __name__ == "__main__":
    main()
