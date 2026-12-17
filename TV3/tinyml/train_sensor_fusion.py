import json
import os
import time
import numpy as np

# ==============================================================================
# 5-Sensor Multimodal Safety Fusion TinyML Trainer (Stage 2 - v2 Multi-Horizon)
# Inputs (12-D derived from 5 physical/edge sensors + 16s temporal ring buffer):
#   0: temp_med3        (Sensor 1: 3-sec median RS485 Temperature, degC)
#   1: gas_med3         (Sensor 2: 3-sec median MQ-2 Gas Concentration, ppm)
#   2: ble_present      (Sensor 3: BLE Resident Presence, 0 or 1)
#   3: audio_gas_prob   (Sensor 4: Audio TinyML gas_hissing EMA prob, 0..1)
#   4: audio_smoke_prob (Sensor 5: Audio TinyML smoke_alarm EMA prob, 0..1)
#   5: audio_streak_s   (Temporal persistence of danger audio cue, seconds)
#   6: gas_delta_4s     (Short-term gas trend over last ~4s, ppm)
#   7: temp_delta_4s    (Short-term temp trend over last ~4s, degC)
#   8: gas_delta_15s    (Slow-leak gas trend over last ~15s, ppm)
#   9: gas_mono         (Monotonicity of rising gas steps over 4s, 0.0..1.0)
#  10: gas_above_base   (Elevation above adaptive MQ-2 clean baseline, ppm >= 0)
#  11: gas_spike_excess (Transient spike excess max(0, raw_gas - gas_med3), ppm)
# Output Classes (4):
#   0 = SAFE     (Normal / safe cooking / filtered 1s spike -> Fan OFF, Buzzer OFF)
#   1 = SUSPECT  (Insufficient evidence -> Monitor only, Fan OFF, Buzzer OFF)
#   2 = WARNING  (Early ventilation / audio-only spoof guard -> Fan ON, Buzzer OFF)
#   3 = CRITICAL (Confirmed hazard / dangerous trend / hard limit -> Fan ON, Buzzer ON)
# ==============================================================================

SEED = 2026
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
FIRMWARE_INCLUDE_DIR = os.path.normpath(os.path.join(BASE_DIR, "..", "firmware", "include"))
HEADER_PATH = os.path.join(FIRMWARE_INCLUDE_DIR, "safety_fusion_model.h")
REPORT_PATH = os.path.join(BASE_DIR, "dataset_tinyml", "fusion_evaluation_report.json")

CLASSES = ["SAFE", "SUSPECT", "WARNING", "CRITICAL"]
FEATURE_NAMES = [
    "temp_med3",
    "gas_med3",
    "ble_present",
    "audio_gas_prob",
    "audio_smoke_prob",
    "audio_streak_s",
    "gas_delta_4s",
    "temp_delta_4s",
    "gas_delta_15s",
    "gas_mono",
    "gas_above_base",
    "gas_spike_excess",
]


def ground_truth_rule(x: np.ndarray) -> int:
    """
    Strict multimodal cross-verification & multi-horizon trend labeling policy (v2):
    - Anti-Spoofing (1A & 2A): Neither audio-only gas_hissing nor audio-only smoke_alarm
      can trigger CRITICAL when Gas & Temp show no physical corroboration.
    - Spike Rejection (3A): 1-second transient MQ-2 spikes (< 650 ppm) are filtered via
      3-second median (gas_med3), while sustained >= 300 ppm or extreme >= 650 ppm rupture
      triggers the High-Assurance Safety Shield.
    - Early Trend Detection: Detects fast monotonic surges (4s) even while BLE=1,
      ultra-slow leaks (15s) while unattended, and Joule-Thomson localized cooling.
    """
    (
        temp_c,
        gas_med3,
        ble,
        p_gas,
        p_smk,
        streak_s,
        d_gas_4s,
        d_temp_4s,
        d_gas_15s,
        gas_mono,
        gas_above_base,
        gas_spike_excess,
    ) = [float(v) for v in x]
    ble_on = ble >= 0.5
    raw_gas_est = gas_med3 + max(0.0, gas_spike_excess)

    # ------------------------------------------------------------------
    # CRITICAL (3): Confirmed gas leak, rapid/slow dangerous trend, or fire
    # ------------------------------------------------------------------
    if gas_med3 >= 300.0 or raw_gas_est >= 650.0:
        return 3
    if temp_c >= 55.0:
        return 3
    if temp_c >= 48.0 and (gas_med3 >= 200.0 or d_temp_4s >= 4.0 or p_smk >= 0.65):
        return 3
    # Cross-verified smoke alarm (1A: requires physical temp/gas corroboration)
    if p_smk >= 0.72 and streak_s >= 1.5 and (
        temp_c >= 40.0 or d_temp_4s >= 2.0 or gas_med3 >= 175.0 or d_gas_4s >= 15.0 or gas_above_base >= 45.0
    ):
        return 3
    # Cross-verified REAL gas leak (Resident Present): Audio hiss + Gas/Delta/Baseline
    if p_gas >= 0.70 and streak_s >= 1.5 and (
        gas_med3 >= 175.0 or d_gas_4s >= 15.0 or gas_above_base >= 40.0
    ):
        return 3
    # Cross-verified REAL gas leak (Unattended BLE=0): stricter sensitivity
    if (not ble_on) and p_gas >= 0.70 and streak_s >= 1.5 and (
        gas_med3 >= 160.0 or d_gas_4s >= 12.0 or gas_above_base >= 30.0
    ):
        return 3
    # Rapid monotonic gas surge even while resident is present (silent leak before 300 ppm)
    if gas_med3 >= 220.0 and d_gas_4s >= 45.0 and gas_mono >= 0.75:
        return 3
    # Unattended rising gas leak (fast 4s OR ultra-slow 15s persistent trend)
    if (not ble_on) and gas_med3 >= 205.0 and gas_mono >= 0.75 and (d_gas_4s >= 12.0 or d_gas_15s >= 25.0):
        return 3
    if (not ble_on) and gas_med3 >= 220.0 and d_gas_4s >= 15.0:
        return 3
    # High-pressure gas leak localized Joule-Thomson cooling (gas surging + temp dropping)
    if gas_med3 >= 185.0 and d_gas_4s >= 25.0 and gas_mono >= 0.75 and d_temp_4s <= -1.5:
        return 3

    # ------------------------------------------------------------------
    # WARNING (2): Early ventilation (Fan ON, Buzzer OFF)
    # ------------------------------------------------------------------
    if gas_med3 >= 200.0:
        return 2
    if (not ble_on) and gas_med3 >= 190.0:
        return 2
    # Early monotonic gas leak trend below 200 ppm (165..199 ppm)
    if gas_med3 >= 165.0 and gas_mono >= 0.75 and (d_gas_4s >= 20.0 or d_gas_15s >= 30.0):
        return 2
    # Sustained rise above adaptive MQ-2 baseline
    if gas_above_base >= 55.0 and d_gas_15s >= 25.0 and gas_mono >= 0.50:
        return 2
    if temp_c >= 46.0:
        return 2
    # Sustained audio-only gas hiss or smoke alarm WITHOUT sensor confirmation (Anti-Spoofing)
    if (p_gas >= 0.70 or p_smk >= 0.72) and streak_s >= 2.0:
        return 2

    # ------------------------------------------------------------------
    # SUSPECT (1): Brief / ambiguous cue -> Monitor only (Fan OFF, Buzzer OFF)
    # ------------------------------------------------------------------
    if (p_gas >= 0.55 or p_smk >= 0.55) and 0.4 <= streak_s < 2.0:
        return 1
    if gas_med3 >= 170.0 or (gas_med3 >= 155.0 and (d_gas_4s >= 18.0 or d_gas_15s >= 25.0)):
        return 1

    # ------------------------------------------------------------------
    # SAFE (0): Normal room, safe cooking, recovery, or filtered 1s spike
    # ------------------------------------------------------------------
    return 0


def generate_dataset(n_total: int = 16000, seed: int = SEED):
    """Sample balanced, realistic scenarios covering all v2 safety/trend/anti-spoof/spike regimes."""
    rng = np.random.default_rng(seed)
    X_list, y_list = [], []

    def add_sample(temp, gas, ble, pg, ps, st, dg4, dt4, dg15, mono, above, spike):
        row = np.array([
            np.clip(temp, 15.0, 90.0),
            np.clip(gas, 40.0, 1000.0),
            float(ble),
            np.clip(pg, 0.0, 1.0),
            np.clip(ps, 0.0, 1.0),
            np.clip(st, 0.0, 6.0),
            np.clip(dg4, -80.0, 400.0),
            np.clip(dt4, -10.0, 35.0),
            np.clip(dg15, -120.0, 500.0),
            np.clip(mono, 0.0, 1.0),
            np.clip(above, 0.0, 600.0),
            np.clip(spike, 0.0, 700.0),
        ], dtype=np.float32)
        X_list.append(row)
        y_list.append(ground_truth_rule(row))

    per_bucket = n_total // 14

    # 1. Normal room, safe cooking (temp rising gently, gas stable), & ventilation recovery (SAFE)
    for _ in range(per_bucket):
        ble = rng.choice([0.0, 1.0], p=[0.35, 0.65])
        temp = rng.uniform(24.0, 44.0) if ble > 0.5 else rng.uniform(22.0, 36.0)
        base = rng.uniform(95.0, 145.0)
        gas = rng.uniform(max(80.0, base - 10.0), min(166.0, base + 25.0))
        pg = rng.uniform(0.0, 0.52)
        ps = rng.uniform(0.0, 0.50)
        st = 0.0
        dg4 = rng.uniform(-60.0, 14.0)
        dt4 = rng.uniform(-8.0, 2.8)
        dg15 = rng.uniform(-90.0, 18.0)
        mono = rng.choice([0.0, 0.25, 0.50], p=[0.50, 0.35, 0.15])
        above = max(0.0, gas - base)
        spike = rng.uniform(0.0, 15.0)
        add_sample(temp, gas, ble, pg, ps, st, dg4, dt4, dg15, mono, above, spike)

    # 2. 1-Second Transient MQ-2 Spike Rejection (alcohol puff / wind gust up to 310..480 ppm -> SAFE)
    for _ in range(per_bucket):
        ble = rng.choice([0.0, 1.0], p=[0.40, 0.60])
        temp = rng.uniform(25.0, 41.0)
        base = rng.uniform(100.0, 140.0)
        gas_med = rng.uniform(base - 5.0, min(152.0, base + 15.0))
        raw_spike = rng.uniform(250.0, 490.0)
        spike_excess = max(0.0, raw_spike - gas_med)
        pg = rng.uniform(0.0, 0.45)
        ps = rng.uniform(0.0, 0.40)
        st = 0.0
        dg4 = rng.uniform(-4.0, 10.0)
        dt4 = rng.uniform(-1.0, 1.5)
        dg15 = rng.uniform(-6.0, 14.0)
        mono = rng.choice([0.0, 0.25], p=[0.4, 0.6])
        above = max(0.0, gas_med - base)
        add_sample(temp, gas_med, ble, pg, ps, st, dg4, dt4, dg15, mono, above, spike_excess)

    # 3. SAFE with residual decaying EMA probabilities (streak=0) after brief sound or alarm clear
    for _ in range(per_bucket):
        ble = rng.choice([0.0, 1.0], p=[0.35, 0.65])
        temp = rng.uniform(25.0, 42.0)
        base = rng.uniform(100.0, 135.0)
        gas = rng.uniform(95.0, 162.0)
        pg = rng.uniform(0.0, 0.65)
        ps = rng.uniform(0.0, 0.52)
        st = 0.0
        dg4 = rng.uniform(-50.0, 12.0)
        dt4 = rng.uniform(-6.0, 2.2)
        dg15 = rng.uniform(-80.0, 15.0)
        mono = rng.choice([0.0, 0.25, 0.50], p=[0.6, 0.3, 0.1])
        above = max(0.0, gas - base)
        spike = rng.uniform(0.0, 12.0)
        add_sample(temp, gas, ble, pg, ps, st, dg4, dt4, dg15, mono, above, spike)

    # 4. Brief audio spike / frying sizzle ambiguity (SUSPECT)
    for _ in range(per_bucket):
        ble = rng.choice([0.0, 1.0], p=[0.30, 0.70])
        is_gas_cue = rng.random() < 0.65
        pg = rng.uniform(0.56, 0.96) if is_gas_cue else rng.uniform(0.02, 0.25)
        ps = rng.uniform(0.02, 0.25) if is_gas_cue else rng.uniform(0.56, 0.96)
        st = rng.uniform(0.5, 1.95) if is_gas_cue else rng.uniform(0.5, 1.95)
        base = rng.uniform(105.0, 135.0)
        gas = rng.uniform(95.0, 154.0)
        temp = rng.uniform(26.0, 39.0)
        dg4 = rng.uniform(-4.0, 11.0)
        dt4 = rng.uniform(-0.5, 1.5)
        dg15 = rng.uniform(-5.0, 16.0)
        mono = rng.choice([0.0, 0.25, 0.50], p=[0.4, 0.4, 0.2])
        above = max(0.0, gas - base)
        spike = rng.uniform(0.0, 15.0)
        add_sample(temp, gas, ble, pg, ps, st, dg4, dt4, dg15, mono, above, spike)

    # 5. Mild gas bump (170-198 ppm) without monotonic surge or alarm (SUSPECT)
    for _ in range(per_bucket):
        ble = 1.0
        temp = rng.uniform(27.0, 44.0)
        base = rng.uniform(125.0, 155.0)
        gas = rng.uniform(170.0, 198.0)
        pg = rng.uniform(0.02, 0.48)
        ps = rng.uniform(0.01, 0.30)
        st = 0.0 if max(pg, ps) < 0.55 else rng.uniform(0.5, 1.3)
        dg4 = rng.uniform(-6.0, 18.0)
        dt4 = rng.uniform(-0.5, 2.2)
        dg15 = rng.uniform(-8.0, 22.0)
        mono = rng.choice([0.0, 0.25, 0.50], p=[0.35, 0.35, 0.30])
        above = max(0.0, gas - base)
        spike = rng.uniform(0.0, 15.0)
        add_sample(temp, gas, ble, pg, ps, st, dg4, dt4, dg15, mono, above, spike)

    # 6. Early warning: moderate gas 200-295 ppm (slow/steady) or hot stove 46-54.5 C (WARNING)
    for _ in range(per_bucket):
        ble = rng.choice([0.0, 1.0], p=[0.25, 0.75])
        base = rng.uniform(105.0, 140.0)
        if rng.random() < 0.70:
            gas = rng.uniform(200.0, 295.0) if ble > 0.5 else rng.uniform(191.0, 218.0)
            temp = rng.uniform(26.0, 45.5)
            dg4 = rng.uniform(-8.0, 11.0) if ble < 0.5 else rng.uniform(-5.0, 35.0)
            dg15 = rng.uniform(-10.0, 20.0) if ble < 0.5 else rng.uniform(-5.0, 50.0)
            mono = rng.choice([0.0, 0.25, 0.50], p=[0.3, 0.4, 0.3])
        else:
            gas = rng.uniform(110.0, 195.0)
            temp = rng.uniform(46.2, 54.5)
            dg4 = rng.uniform(-5.0, 14.0)
            dg15 = rng.uniform(-5.0, 20.0)
            mono = rng.choice([0.0, 0.25, 0.50], p=[0.4, 0.4, 0.2])
        pg = rng.uniform(0.02, 0.45)
        ps = rng.uniform(0.01, 0.35)
        st = 0.0
        dt4 = rng.uniform(0.0, 3.6)
        above = max(0.0, gas - base)
        spike = rng.uniform(0.0, 20.0)
        add_sample(temp, gas, ble, pg, ps, st, dg4, dt4, dg15, mono, above, spike)

    # 7. Early Monotonic Gas Leak Trend below 200 ppm (165..199 ppm) -> WARNING (Fan ON early!)
    for _ in range(per_bucket):
        ble = rng.choice([0.0, 1.0], p=[0.35, 0.65])
        temp = rng.uniform(25.0, 43.0)
        base = rng.uniform(100.0, 130.0)
        gas = rng.uniform(166.0, 198.0)
        pg = rng.uniform(0.02, 0.48)
        ps = rng.uniform(0.01, 0.25)
        st = 0.0
        dg4 = rng.uniform(20.0, 55.0)
        dg15 = rng.uniform(32.0, 85.0)
        mono = rng.choice([0.75, 1.0], p=[0.35, 0.65])
        dt4 = rng.uniform(-0.8, 2.0)
        above = max(0.0, gas - base)
        spike = rng.uniform(0.0, 15.0)
        add_sample(temp, gas, ble, pg, ps, st, dg4, dt4, dg15, mono, above, spike)

    # 8. Audio-Only Anti-Spoofing (BOTH gas_hissing AND smoke_alarm >= 2.0s WITHOUT sensor confirmation -> WARNING)
    for _ in range(per_bucket):
        ble = rng.choice([0.0, 1.0], p=[0.45, 0.55])
        temp = rng.uniform(24.0, 39.0)
        base = rng.uniform(105.0, 135.0)
        gas = rng.uniform(95.0, min(155.0, base + 25.0))
        if rng.random() < 0.55:
            pg = rng.uniform(0.72, 0.99)
            ps = rng.uniform(0.01, 0.18)
        else:
            pg = rng.uniform(0.01, 0.18)
            ps = rng.uniform(0.74, 0.99)
        st = rng.uniform(2.0, 6.0)
        dg4 = rng.uniform(-8.0, 10.0)
        dt4 = rng.uniform(-1.0, 1.6)
        dg15 = rng.uniform(-10.0, 15.0)
        mono = rng.choice([0.0, 0.25, 0.50], p=[0.5, 0.35, 0.15])
        above = max(0.0, gas - base)
        spike = rng.uniform(0.0, 12.0)
        add_sample(temp, gas, ble, pg, ps, st, dg4, dt4, dg15, mono, above, spike)

    # 9. CRITICAL via Hard Physical Limits (gas_med3 >= 300, raw rupture >= 650, temp >= 55, or temp>=48 + secondary)
    for _ in range(per_bucket):
        ble = rng.choice([0.0, 1.0], p=[0.5, 0.5])
        base = rng.uniform(105.0, 140.0)
        mode = rng.integers(0, 4)
        spike = rng.uniform(0.0, 25.0)
        if mode == 0:
            gas = rng.uniform(300.0, 700.0)
            temp = rng.uniform(25.0, 52.0)
            dt4 = rng.uniform(-1.0, 6.0)
        elif mode == 1:
            gas = rng.uniform(110.0, 380.0)
            temp = rng.uniform(55.2, 80.0)
            dt4 = rng.uniform(2.0, 18.0)
        elif mode == 2:
            gas = rng.uniform(202.0, 295.0)
            temp = rng.uniform(48.2, 54.8)
            dt4 = rng.uniform(4.2, 12.0)
        else:  # Extreme pipe rupture raw_gas >= 650 ppm
            gas = rng.uniform(130.0, 280.0)
            spike = rng.uniform(660.0 - gas, 700.0)
            temp = rng.uniform(25.0, 40.0)
            dt4 = rng.uniform(-2.0, 2.0)
        pg = rng.uniform(0.05, 0.95)
        ps = rng.uniform(0.02, 0.95)
        st = rng.uniform(0.0, 4.5)
        dg4 = rng.uniform(10.0, 180.0)
        dg15 = rng.uniform(20.0, 280.0)
        mono = rng.choice([0.50, 0.75, 1.0], p=[0.2, 0.3, 0.5])
        above = max(0.0, gas - base)
        add_sample(temp, gas, ble, pg, ps, st, dg4, dt4, dg15, mono, above, spike)

    # 10. CRITICAL via Rapid Monotonic Surge while Present (BLE=1, 220..295 ppm, dGas_4s >= 45)
    for _ in range(per_bucket):
        ble = 1.0
        temp = rng.uniform(25.0, 45.0)
        base = rng.uniform(100.0, 135.0)
        gas = rng.uniform(222.0, 296.0)
        pg = rng.uniform(0.02, 0.50)
        ps = rng.uniform(0.01, 0.25)
        st = 0.0
        dg4 = rng.uniform(46.0, 140.0)
        dg15 = rng.uniform(65.0, 190.0)
        mono = rng.choice([0.75, 1.0], p=[0.30, 0.70])
        dt4 = rng.uniform(-1.0, 3.0)
        above = max(0.0, gas - base)
        spike = rng.uniform(0.0, 25.0)
        add_sample(temp, gas, ble, pg, ps, st, dg4, dt4, dg15, mono, above, spike)

    # 11. CRITICAL via Unattended Slow (15s) or Medium (4s) Persistent Gas Leak (BLE=0, 205..295 ppm)
    for _ in range(per_bucket):
        ble = 0.0
        temp = rng.uniform(24.0, 40.0)
        base = rng.uniform(100.0, 135.0)
        gas = rng.uniform(206.0, 295.0)
        pg = rng.uniform(0.02, 0.45)
        ps = rng.uniform(0.01, 0.20)
        st = 0.0
        if rng.random() < 0.55:  # Ultra-slow +1.5..3 ppm/s caught by 15s horizon
            dg4 = rng.uniform(5.0, 13.0)
            dg15 = rng.uniform(26.0, 85.0)
        else:  # Medium leak caught by 4s horizon
            dg4 = rng.uniform(14.0, 65.0)
            dg15 = rng.uniform(30.0, 140.0)
        mono = rng.choice([0.75, 1.0], p=[0.30, 0.70])
        dt4 = rng.uniform(-1.0, 2.0)
        above = max(0.0, gas - base)
        spike = rng.uniform(0.0, 15.0)
        add_sample(temp, gas, ble, pg, ps, st, dg4, dt4, dg15, mono, above, spike)

    # 12. CRITICAL via Cross-Verified Multimodal Audio + Sensor Fusion (gas_hissing & smoke_alarm)
    for _ in range(per_bucket):
        mode = rng.integers(0, 3)
        base = rng.uniform(100.0, 135.0)
        if mode == 0:  # Unattended gas hiss + gas/delta/above_base
            ble = 0.0
            temp = rng.uniform(24.0, 39.0)
            gas = rng.uniform(162.0, 265.0) if rng.random() < 0.55 else rng.uniform(130.0, 190.0)
            pg, ps, st = rng.uniform(0.72, 0.99), rng.uniform(0.01, 0.15), rng.uniform(1.55, 5.0)
            dg4 = rng.uniform(13.0, 65.0)
            dg15 = rng.uniform(18.0, 110.0)
            dt4 = rng.uniform(-1.0, 2.0)
        elif mode == 1:  # Attended gas hiss + gas/delta/above_base
            ble = 1.0
            temp = rng.uniform(26.0, 45.0)
            gas = rng.uniform(178.0, 290.0) if rng.random() < 0.55 else rng.uniform(140.0, 210.0)
            pg, ps, st = rng.uniform(0.72, 0.99), rng.uniform(0.01, 0.15), rng.uniform(1.55, 5.0)
            dg4 = rng.uniform(16.0, 80.0)
            dg15 = rng.uniform(22.0, 130.0)
            dt4 = rng.uniform(-0.5, 3.5)
        else:  # Cross-verified smoke alarm + temp/dTemp/gas corroboration
            ble = rng.choice([0.0, 1.0])
            corrob = rng.integers(0, 3)
            if corrob == 0:
                temp, dt4, gas, dg4 = rng.uniform(40.5, 54.0), rng.uniform(0.5, 7.0), rng.uniform(115.0, 240.0), rng.uniform(0.0, 30.0)
            elif corrob == 1:
                temp, dt4, gas, dg4 = rng.uniform(32.0, 46.0), rng.uniform(2.2, 8.0), rng.uniform(115.0, 220.0), rng.uniform(0.0, 25.0)
            else:
                temp, dt4, gas, dg4 = rng.uniform(27.0, 42.0), rng.uniform(0.0, 3.0), rng.uniform(178.0, 275.0), rng.uniform(15.0, 55.0)
            pg, ps, st = rng.uniform(0.01, 0.18), rng.uniform(0.74, 0.99), rng.uniform(1.55, 5.0)
            dg15 = rng.uniform(dg4, dg4 + 45.0)
        mono = rng.choice([0.50, 0.75, 1.0], p=[0.25, 0.35, 0.40])
        above = max(0.0, gas - base)
        spike = rng.uniform(0.0, 20.0)
        add_sample(temp, gas, ble, pg, ps, st, dg4, dt4, dg15, mono, above, spike)

    # 13. CRITICAL via Joule-Thomson localized cooling (high-pressure gas jet drops temp while surging gas)
    for _ in range(per_bucket // 2):
        ble = rng.choice([0.0, 1.0])
        temp = rng.uniform(22.0, 38.0)
        base = rng.uniform(100.0, 130.0)
        gas = rng.uniform(186.0, 280.0)
        pg = rng.uniform(0.10, 0.95)
        ps = rng.uniform(0.01, 0.15)
        st = rng.uniform(0.0, 3.0) if pg >= 0.55 else 0.0
        dg4 = rng.uniform(26.0, 90.0)
        dg15 = rng.uniform(35.0, 150.0)
        dt4 = rng.uniform(-5.5, -1.6)
        mono = rng.choice([0.75, 1.0], p=[0.3, 0.7])
        above = max(0.0, gas - base)
        spike = rng.uniform(0.0, 20.0)
        add_sample(temp, gas, ble, pg, ps, st, dg4, dt4, dg15, mono, above, spike)

    # 14. Random uniform boundary jitter across whole 12-D space
    while len(X_list) < n_total:
        ble = float(rng.integers(0, 2))
        temp = rng.uniform(22.0, 62.0)
        base = rng.uniform(95.0, 150.0)
        gas = rng.uniform(90.0, 380.0)
        pg = rng.uniform(0.0, 1.0)
        ps = rng.uniform(0.0, 1.0 - pg)
        st = rng.uniform(0.0, 5.0) if max(pg, ps) >= 0.55 else 0.0
        dg4 = rng.uniform(-15.0, 110.0)
        dt4 = rng.uniform(-4.0, 10.0)
        dg15 = rng.uniform(-25.0, 180.0)
        mono = rng.choice([0.0, 0.25, 0.50, 0.75, 1.0])
        above = max(0.0, gas - base)
        spike = rng.uniform(0.0, 220.0) if rng.random() < 0.20 else rng.uniform(0.0, 20.0)
        add_sample(temp, gas, ble, pg, ps, st, dg4, dt4, dg15, mono, above, spike)

    X = np.array(X_list, dtype=np.float32)
    y = np.array(y_list, dtype=np.int64)
    perm = rng.permutation(len(X))
    return X[perm], y[perm]


def softmax(logits: np.ndarray) -> np.ndarray:
    s = logits - np.max(logits, axis=1, keepdims=True)
    e = np.exp(s)
    return e / np.sum(e, axis=1, keepdims=True)


def forward(X: np.ndarray, params: dict):
    a1 = np.maximum(0.0, X @ params["W1"] + params["b1"])
    a2 = np.maximum(0.0, a1 @ params["W2"] + params["b2"])
    logits = a2 @ params["W3"] + params["b3"]
    return softmax(logits)


def _round_half_away_from_zero(arr: np.ndarray) -> np.ndarray:
    return np.where(arr >= 0.0, np.floor(arr + 0.5), np.ceil(arr - 0.5)).astype(np.int32)


def quantize_fusion_int8(params: dict, X_cal: np.ndarray) -> dict:
    """Full-Integer INT8 PTQ (TFLite Micro spec: symmetric per-channel int8 weights, zp=-128 ReLU int8 activations)."""
    a1_cal = np.maximum(0.0, X_cal @ params["W1"] + params["b1"])
    a2_cal = np.maximum(0.0, a1_cal @ params["W2"] + params["b2"])

    s_x = max(float(np.max(np.abs(X_cal))) / 127.0, 1e-6)
    s_a1 = max(float(np.max(a1_cal)) / 255.0, 1e-6)
    s_a2 = max(float(np.max(a2_cal)) / 255.0, 1e-6)

    def q_per_ch(W: np.ndarray):
        sw = np.maximum(np.max(np.abs(W), axis=0) / 127.0, 1e-8).astype(np.float32)
        Wq = np.clip(np.round(W / sw[None, :]), -127, 127).astype(np.int8)
        return Wq, sw

    W1_q, sw1 = q_per_ch(params["W1"])
    W2_q, sw2 = q_per_ch(params["W2"])
    W3_q, sw3 = q_per_ch(params["W3"])

    b1_q = np.round(params["b1"] / (s_x * sw1)).astype(np.int32)
    m1_req = ((s_x * sw1) / s_a1).astype(np.float32)

    b2_q = (
        np.round(params["b2"] / (s_a1 * sw2)).astype(np.int64)
        + 128 * np.sum(W2_q.astype(np.int64), axis=0)
    ).astype(np.int32)
    m2_req = ((s_a1 * sw2) / s_a2).astype(np.float32)

    b3_q = (
        np.round(params["b3"] / (s_a2 * sw3)).astype(np.int64)
        + 128 * np.sum(W3_q.astype(np.int64), axis=0)
    ).astype(np.int32)
    m3_deq = (s_a2 * sw3).astype(np.float32)

    wb_bytes = int(W1_q.size + W2_q.size + W3_q.size + (b1_q.size + b2_q.size + b3_q.size) * 4)
    sc_bytes = int((m1_req.size + m2_req.size + m3_deq.size) * 4 + 4)
    return {
        "inv_s_x": np.float32(1.0 / s_x),
        "W1_q": W1_q, "b1_q": b1_q, "m1_req": m1_req,
        "W2_q": W2_q, "b2_q": b2_q, "m2_req": m2_req,
        "W3_q": W3_q, "b3_q": b3_q, "m3_deq": m3_deq,
        "int8_weights_biases_bytes": wb_bytes,
        "int8_total_bytes": wb_bytes + sc_bytes,
    }


def forward_int8(X: np.ndarray, qp: dict) -> np.ndarray:
    x_q = np.clip(_round_half_away_from_zero(X * float(qp["inv_s_x"])), -127, 127).astype(np.int8)
    acc1 = x_q.astype(np.int32) @ qp["W1_q"].astype(np.int32) + qp["b1_q"][None, :]
    h1_q = np.where(
        acc1 <= 0,
        -128,
        np.clip(_round_half_away_from_zero(np.maximum(acc1, 0).astype(np.float32) * qp["m1_req"][None, :]) - 128, -128, 127),
    ).astype(np.int8)
    acc2 = h1_q.astype(np.int32) @ qp["W2_q"].astype(np.int32) + qp["b2_q"][None, :]
    h2_q = np.where(
        acc2 <= 0,
        -128,
        np.clip(_round_half_away_from_zero(np.maximum(acc2, 0).astype(np.float32) * qp["m2_req"][None, :]) - 128, -128, 127),
    ).astype(np.int8)
    acc3 = h2_q.astype(np.int32) @ qp["W3_q"].astype(np.int32) + qp["b3_q"][None, :]
    return softmax(acc3.astype(np.float32) * qp["m3_deq"][None, :])


def apply_simplex_safety_shield(raw_x: np.ndarray, mlp_cls: int):
    """
    Adaptive Simplex Architecture / Runtime Assurance (RTA) Safety Shield (v2):
    - The trained 12-D INT8 Fusion MLP is the primary (High-Performance) controller.
    - Deterministic High-Assurance (HA) guardrails act STRICTLY as one-way escalate-only
      overrides when indisputable physical life-safety invariants are violated.
    - Enforces 3-second median spike immunity (1s transient spikes < 650 ppm are never escalated)
      and full audio anti-spoofing (uncorroborated gas_hissing / smoke_alarm never escalated to CRITICAL).
    """
    (
        temp_c,
        gas_med3,
        ble,
        p_gas,
        p_smk,
        streak_s,
        d_gas_4s,
        d_temp_4s,
        d_gas_15s,
        gas_mono,
        gas_above_base,
        gas_spike_excess,
    ) = [float(v) for v in raw_x]
    ble_on = ble >= 0.5
    raw_gas_est = gas_med3 + max(0.0, gas_spike_excess)

    ha_critical = (
        (gas_med3 >= 300.0)
        or (raw_gas_est >= 650.0)
        or (temp_c >= 55.0)
        or (temp_c >= 48.0 and (gas_med3 >= 200.0 or d_temp_4s >= 4.0 or p_smk >= 0.65))
        or (p_smk >= 0.72 and streak_s >= 1.5 and (temp_c >= 40.0 or d_temp_4s >= 2.0 or gas_med3 >= 175.0 or d_gas_4s >= 15.0 or gas_above_base >= 45.0))
        or (p_gas >= 0.70 and streak_s >= 1.5 and (gas_med3 >= 175.0 or d_gas_4s >= 15.0 or gas_above_base >= 40.0))
        or ((not ble_on) and p_gas >= 0.70 and streak_s >= 1.5 and (gas_med3 >= 160.0 or d_gas_4s >= 12.0 or gas_above_base >= 30.0))
        or (gas_med3 >= 220.0 and d_gas_4s >= 45.0 and gas_mono >= 0.75)
        or ((not ble_on) and gas_med3 >= 205.0 and gas_mono >= 0.75 and (d_gas_4s >= 12.0 or d_gas_15s >= 25.0))
        or ((not ble_on) and gas_med3 >= 220.0 and d_gas_4s >= 15.0)
        or (gas_med3 >= 185.0 and d_gas_4s >= 25.0 and gas_mono >= 0.75 and d_temp_4s <= -1.5)
    )
    ha_min_vent = (
        (gas_med3 >= 200.0)
        or ((not ble_on) and gas_med3 >= 190.0)
        or (gas_med3 >= 165.0 and gas_mono >= 0.75 and (d_gas_4s >= 20.0 or d_gas_15s >= 30.0))
    )

    if ha_critical and mlp_cls < 3:
        return 3, True
    if ha_min_vent and mlp_cls < 2:
        return 2, True
    return mlp_cls, False


def train_fusion_mlp(X_tr: np.ndarray, y_tr: np.ndarray, h1: int = 32, h2: int = 16, epochs: int = 420, seed: int = SEED):
    rng = np.random.default_rng(seed)
    n, d = X_tr.shape
    c = len(CLASSES)
    counts = np.bincount(y_tr, minlength=c).astype(np.float32)
    cw = np.sum(counts) / (c * np.maximum(counts, 1.0))
    sw = cw[y_tr]
    sw /= np.mean(sw)

    params = {
        "W1": (rng.standard_normal((d, h1)) * np.sqrt(2.0 / d)).astype(np.float32),
        "b1": np.zeros(h1, dtype=np.float32),
        "W2": (rng.standard_normal((h1, h2)) * np.sqrt(2.0 / h1)).astype(np.float32),
        "b2": np.zeros(h2, dtype=np.float32),
        "W3": (rng.standard_normal((h2, c)) * np.sqrt(2.0 / h2)).astype(np.float32),
        "b3": np.zeros(c, dtype=np.float32),
    }
    m = {k: np.zeros_like(v) for k, v in params.items()}
    v = {k: np.zeros_like(v) for k, v in params.items()}
    b1, b2, eps = 0.9, 0.999, 1e-8
    bs = 128
    wd = 3.5e-4
    step = 0

    for ep in range(epochs):
        lr = 0.008 * (0.05 + 0.95 * 0.5 * (1.0 + np.cos(np.pi * ep / epochs)))
        perm = rng.permutation(n)
        for st_idx in range(0, n, bs):
            idx = perm[st_idx : st_idx + bs]
            xb, yb, wb = X_tr[idx], y_tr[idx], sw[idx]
            z1 = xb @ params["W1"] + params["b1"]
            a1 = np.maximum(0.0, z1)
            z2 = a1 @ params["W2"] + params["b2"]
            a2 = np.maximum(0.0, z2)
            logits = a2 @ params["W3"] + params["b3"]
            probs = softmax(logits)

            oh = np.zeros_like(probs)
            oh[np.arange(len(yb)), yb] = 1.0
            dlogits = (probs - oh) * wb[:, None] / len(yb)

            grads = {
                "W3": a2.T @ dlogits + wd * params["W3"],
                "b3": np.sum(dlogits, axis=0),
            }
            da2 = dlogits @ params["W3"].T
            dz2 = da2 * (z2 > 0)
            grads["W2"] = a1.T @ dz2 + wd * params["W2"]
            grads["b2"] = np.sum(dz2, axis=0)
            da1 = dz2 @ params["W2"].T
            dz1 = da1 * (z1 > 0)
            grads["W1"] = xb.T @ dz1 + wd * params["W1"]
            grads["b1"] = np.sum(dz1, axis=0)

            step += 1
            for k in params:
                m[k] = b1 * m[k] + (1.0 - b1) * grads[k]
                v[k] = b2 * v[k] + (1.0 - b2) * (grads[k] ** 2)
                mh = m[k] / (1.0 - b1 ** step)
                vh = v[k] / (1.0 - b2 ** step)
                params[k] -= lr * mh / (np.sqrt(vh) + eps)

    return params


def export_header(
    qparams: dict,
    feat_mean: np.ndarray,
    feat_std: np.ndarray,
    test_acc_mlp_fp32: float,
    test_acc_mlp_int8: float,
    test_acc_shield: float,
    shield_rate: float,
):
    def fmt_f(arr: np.ndarray, per_line: int = 6) -> str:
        flat = arr.flatten()
        lines = []
        for i in range(0, len(flat), per_line):
            lines.append("    " + ", ".join(f"{float(v):.7f}f" for v in flat[i : i + per_line]))
        return ",\n".join(lines)

    def fmt_i8(arr: np.ndarray, per_line: int = 16) -> str:
        flat = arr.flatten()
        lines = []
        for i in range(0, len(flat), per_line):
            lines.append("    " + ", ".join(f"{int(v):4d}" for v in flat[i : i + per_line]))
        return ",\n".join(lines)

    def fmt_i32(arr: np.ndarray, per_line: int = 8) -> str:
        flat = arr.flatten()
        lines = []
        for i in range(0, len(flat), per_line):
            lines.append("    " + ", ".join(f"{int(v)}" for v in flat[i : i + per_line]))
        return ",\n".join(lines)

    n_feat, h1 = qparams["W1_q"].shape
    h2 = qparams["W2_q"].shape[1]
    n_cls = len(CLASSES)
    param_count = n_feat * h1 + h1 + h1 * h2 + h2 + h2 * n_cls + n_cls
    int8_bytes = qparams["int8_weights_biases_bytes"]
    int8_total_bytes = qparams["int8_total_bytes"]

    header = f"""#ifndef SAFETY_FUSION_MODEL_H
#define SAFETY_FUSION_MODEL_H

#include <stdint.h>
#include <stdbool.h>
#include <math.h>
#include <stddef.h>

// ============================================================================
// 5-Sensor Multimodal Safety Fusion TinyML v2 (ESP32-S3 / Yolo:UNO)
// Architecture: Adaptive Simplex / Runtime Assurance (ML-First + Life-Safety Shield)
//   - High-Performance (HP) Primary Controller: REAL INT8 Quantized MLP {n_feat} -> {h1} -> {h2} -> {n_cls}
//   - High-Assurance (HA) Safety Shield       : Strictly one-way escalate-only guardrails
//                                               with 3s median spike immunity & full audio anti-spoof
// Inputs (12-D): [temp_med3, gas_med3, ble_present, audio_gas_prob,
//                 audio_smoke_prob, audio_streak_s, gas_delta_4s, temp_delta_4s,
//                 gas_delta_15s, gas_mono, gas_above_base, gas_spike_excess]
// Output       : 0 = SAFE, 1 = SUSPECT, 2 = WARNING, 3 = CRITICAL
// Pure MLP Acc : FP32={test_acc_mlp_fp32 * 100.0:.2f}% | INT8={test_acc_mlp_int8 * 100.0:.2f}%
// With Shield  : {test_acc_shield * 100.0:.2f}% (Shield Intervention Rate: {shield_rate * 100.0:.2f}%)
// ============================================================================

#define FUSION_MODEL_VERSION       2
#define FUSION_NUM_FEATURES        {n_feat}
#define FUSION_HIDDEN1             {h1}
#define FUSION_HIDDEN2             {h2}
#define FUSION_NUM_CLASSES         {n_cls}
#define FUSION_PARAM_COUNT         {param_count}
#define FUSION_QUANTIZED_INT8      1
#define FUSION_MODEL_INT8_BYTES    {int8_bytes}
#define FUSION_MODEL_INT8_TOTAL    {int8_total_bytes}
#define FUSION_INPUT_INV_SCALE     {float(qparams["inv_s_x"]):.7f}f

typedef enum {{
    SAFETY_STATE_SAFE     = 0,
    SAFETY_STATE_SUSPECT  = 1,
    SAFETY_STATE_WARNING  = 2,
    SAFETY_STATE_CRITICAL = 3
}} SafetyFusionState;

static const char* SAFETY_STATE_NAMES[FUSION_NUM_CLASSES] = {{
    "SAFE",
    "SUSPECT",
    "WARNING",
    "CRITICAL"
}};

static const float FUSION_FEAT_MEAN[FUSION_NUM_FEATURES] = {{
{fmt_f(feat_mean)}
}};

static const float FUSION_FEAT_STD[FUSION_NUM_FEATURES] = {{
{fmt_f(feat_std)}
}};

static const int8_t FUSION_W1_Q[FUSION_NUM_FEATURES * FUSION_HIDDEN1] = {{
{fmt_i8(qparams["W1_q"])}
}};
static const int32_t FUSION_B1_Q[FUSION_HIDDEN1] = {{
{fmt_i32(qparams["b1_q"])}
}};
static const float FUSION_M1_REQ[FUSION_HIDDEN1] = {{
{fmt_f(qparams["m1_req"], per_line=8)}
}};

static const int8_t FUSION_W2_Q[FUSION_HIDDEN1 * FUSION_HIDDEN2] = {{
{fmt_i8(qparams["W2_q"])}
}};
static const int32_t FUSION_B2_Q[FUSION_HIDDEN2] = {{
{fmt_i32(qparams["b2_q"])}
}};
static const float FUSION_M2_REQ[FUSION_HIDDEN2] = {{
{fmt_f(qparams["m2_req"], per_line=8)}
}};

static const int8_t FUSION_W3_Q[FUSION_HIDDEN2 * FUSION_NUM_CLASSES] = {{
{fmt_i8(qparams["W3_q"])}
}};
static const int32_t FUSION_B3_Q[FUSION_NUM_CLASSES] = {{
{fmt_i32(qparams["b3_q"])}
}};
static const float FUSION_M3_DEQ[FUSION_NUM_CLASSES] = {{
{fmt_f(qparams["m3_deq"], per_line=4)}
}};

static inline uint8_t safety_fusion_infer_v2(
    float temp_med3,
    float gas_med3,
    bool ble_present,
    float audio_gas_prob,
    float audio_smoke_prob,
    float audio_streak_s,
    float gas_delta_4s,
    float temp_delta_4s,
    float gas_delta_15s,
    float gas_mono,
    float gas_above_base,
    float gas_spike_excess,
    float probs_out[FUSION_NUM_CLASSES],
    float* conf_out,
    bool* shield_triggered_out,
    uint8_t* mlp_raw_cls_out
) {{
    if (gas_above_base < 0.0f) gas_above_base = 0.0f;
    if (gas_spike_excess < 0.0f) gas_spike_excess = 0.0f;
    if (gas_mono < 0.0f) gas_mono = 0.0f;
    if (gas_mono > 1.0f) gas_mono = 1.0f;

    float raw[FUSION_NUM_FEATURES] = {{
        temp_med3,
        gas_med3,
        ble_present ? 1.0f : 0.0f,
        audio_gas_prob,
        audio_smoke_prob,
        audio_streak_s,
        gas_delta_4s,
        temp_delta_4s,
        gas_delta_15s,
        gas_mono,
        gas_above_base,
        gas_spike_excess
    }};

    // 1) High-Performance (HP) Primary Controller: REAL INT8 Quantized Fusion MLP (12->32->16->4)
    int8_t x_q[FUSION_NUM_FEATURES];
    for (int i = 0; i < FUSION_NUM_FEATURES; ++i) {{
        float xn = (raw[i] - FUSION_FEAT_MEAN[i]) / FUSION_FEAT_STD[i];
        int32_t q = (int32_t)lroundf(xn * FUSION_INPUT_INV_SCALE);
        if (q > 127) q = 127;
        if (q < -127) q = -127;
        x_q[i] = (int8_t)q;
    }}

    int8_t h1_q[FUSION_HIDDEN1];
    for (int j = 0; j < FUSION_HIDDEN1; ++j) {{
        int32_t acc = FUSION_B1_Q[j];
        for (int i = 0; i < FUSION_NUM_FEATURES; ++i) {{
            acc += (int32_t)x_q[i] * (int32_t)FUSION_W1_Q[i * FUSION_HIDDEN1 + j];
        }}
        if (acc <= 0) {{
            h1_q[j] = -128;
        }} else {{
            int32_t q = (int32_t)lroundf((float)acc * FUSION_M1_REQ[j]) - 128;
            if (q > 127) q = 127;
            h1_q[j] = (int8_t)q;
        }}
    }}

    int8_t h2_q[FUSION_HIDDEN2];
    for (int j = 0; j < FUSION_HIDDEN2; ++j) {{
        int32_t acc = FUSION_B2_Q[j];
        for (int i = 0; i < FUSION_HIDDEN1; ++i) {{
            acc += (int32_t)h1_q[i] * (int32_t)FUSION_W2_Q[i * FUSION_HIDDEN2 + j];
        }}
        if (acc <= 0) {{
            h2_q[j] = -128;
        }} else {{
            int32_t q = (int32_t)lroundf((float)acc * FUSION_M2_REQ[j]) - 128;
            if (q > 127) q = 127;
            h2_q[j] = (int8_t)q;
        }}
    }}

    float logits[FUSION_NUM_CLASSES];
    float max_l = -1e9f;
    for (int j = 0; j < FUSION_NUM_CLASSES; ++j) {{
        int32_t acc = FUSION_B3_Q[j];
        for (int i = 0; i < FUSION_HIDDEN2; ++i) {{
            acc += (int32_t)h2_q[i] * (int32_t)FUSION_W3_Q[i * FUSION_NUM_CLASSES + j];
        }}
        float l = (float)acc * FUSION_M3_DEQ[j];
        logits[j] = l;
        if (l > max_l) max_l = l;
    }}

    float p_local[FUSION_NUM_CLASSES];
    float exp_sum = 0.0f;
    for (int j = 0; j < FUSION_NUM_CLASSES; ++j) {{
        p_local[j] = expf(logits[j] - max_l);
        exp_sum += p_local[j];
    }}
    uint8_t mlp_cls = 0;
    for (int j = 0; j < FUSION_NUM_CLASSES; ++j) {{
        p_local[j] /= exp_sum;
        if (p_local[j] > p_local[mlp_cls]) mlp_cls = (uint8_t)j;
    }}

    // 2) High-Assurance (HA) Adaptive Simplex Life-Safety Shield (Escalate-Only)
    //    - 3s median spike immunity (1s transient puffs < 650 ppm are filtered)
    //    - Full audio anti-spoof (gas_hissing & smoke_alarm need physical corroboration for CRITICAL)
    float raw_gas_est = gas_med3 + gas_spike_excess;
    bool ha_critical =
        (gas_med3 >= 300.0f) ||
        (raw_gas_est >= 650.0f) ||
        (temp_med3 >= 55.0f) ||
        (temp_med3 >= 48.0f && (gas_med3 >= 200.0f || temp_delta_4s >= 4.0f || audio_smoke_prob >= 0.65f)) ||
        (audio_smoke_prob >= 0.72f && audio_streak_s >= 1.5f &&
            (temp_med3 >= 40.0f || temp_delta_4s >= 2.0f || gas_med3 >= 175.0f || gas_delta_4s >= 15.0f || gas_above_base >= 45.0f)) ||
        (audio_gas_prob >= 0.70f && audio_streak_s >= 1.5f &&
            (gas_med3 >= 175.0f || gas_delta_4s >= 15.0f || gas_above_base >= 40.0f)) ||
        (!ble_present && audio_gas_prob >= 0.70f && audio_streak_s >= 1.5f &&
            (gas_med3 >= 160.0f || gas_delta_4s >= 12.0f || gas_above_base >= 30.0f)) ||
        (gas_med3 >= 220.0f && gas_delta_4s >= 45.0f && gas_mono >= 0.75f) ||
        (!ble_present && gas_med3 >= 205.0f && gas_mono >= 0.75f && (gas_delta_4s >= 12.0f || gas_delta_15s >= 25.0f)) ||
        (!ble_present && gas_med3 >= 220.0f && gas_delta_4s >= 15.0f) ||
        (gas_med3 >= 185.0f && gas_delta_4s >= 25.0f && gas_mono >= 0.75f && temp_delta_4s <= -1.5f);

    bool ha_min_vent =
        (gas_med3 >= 200.0f) ||
        (!ble_present && gas_med3 >= 190.0f) ||
        (gas_med3 >= 165.0f && gas_mono >= 0.75f && (gas_delta_4s >= 20.0f || gas_delta_15s >= 30.0f));

    uint8_t best_cls = mlp_cls;
    bool shield_triggered = false;
    if (ha_critical && best_cls < SAFETY_STATE_CRITICAL) {{
        best_cls = SAFETY_STATE_CRITICAL;
        shield_triggered = true;
    }} else if (ha_min_vent && best_cls < SAFETY_STATE_WARNING) {{
        best_cls = SAFETY_STATE_WARNING;
        shield_triggered = true;
    }}

    if (probs_out != NULL) {{
        for (int j = 0; j < FUSION_NUM_CLASSES; ++j) probs_out[j] = p_local[j];
    }}
    if (conf_out != NULL) {{
        *conf_out = shield_triggered ? 1.0f : p_local[best_cls];
    }}
    if (shield_triggered_out != NULL) {{
        *shield_triggered_out = shield_triggered;
    }}
    if (mlp_raw_cls_out != NULL) {{
        *mlp_raw_cls_out = mlp_cls;
    }}
    return best_cls;
}}

// Backward-compatible 8-feature wrapper (derives default v2 features cleanly)
static inline uint8_t safety_fusion_infer_ex(
    float temp_c,
    float gas_ppm,
    bool ble_present,
    float audio_gas_prob,
    float audio_smoke_prob,
    float audio_streak_s,
    float gas_delta_ppm,
    float temp_delta_c,
    float probs_out[FUSION_NUM_CLASSES],
    float* conf_out,
    bool* shield_triggered_out,
    uint8_t* mlp_raw_cls_out
) {{
    float gas_above = (gas_ppm > 120.0f) ? (gas_ppm - 120.0f) : 0.0f;
    float mono_est = (gas_delta_ppm >= 12.0f) ? 0.75f : 0.0f;
    return safety_fusion_infer_v2(
        temp_c, gas_ppm, ble_present,
        audio_gas_prob, audio_smoke_prob, audio_streak_s,
        gas_delta_ppm, temp_delta_c,
        gas_delta_ppm, mono_est, gas_above, 0.0f,
        probs_out, conf_out, shield_triggered_out, mlp_raw_cls_out
    );
}}

static inline uint8_t safety_fusion_infer(
    float temp_c,
    float gas_ppm,
    bool ble_present,
    float audio_gas_prob,
    float audio_smoke_prob,
    float audio_streak_s,
    float gas_delta_ppm,
    float temp_delta_c,
    float probs_out[FUSION_NUM_CLASSES],
    float* conf_out
) {{
    return safety_fusion_infer_ex(
        temp_c, gas_ppm, ble_present,
        audio_gas_prob, audio_smoke_prob, audio_streak_s,
        gas_delta_ppm, temp_delta_c,
        probs_out, conf_out, NULL, NULL
    );
}}

#endif // SAFETY_FUSION_MODEL_H
"""
    with open(HEADER_PATH, "w", encoding="utf-8") as f:
        f.write(header)


def main():
    t0 = time.time()
    X, y = generate_dataset(n_total=16000, seed=SEED)
    split = int(0.8 * len(X))
    X_tr, y_tr = X[:split], y[:split]
    X_te, y_te = X[split:], y[split:]

    mean = np.mean(X_tr, axis=0)
    std = np.std(X_tr, axis=0) + 1e-6
    X_tr_n = ((X_tr - mean) / std).astype(np.float32)
    X_te_n = ((X_te - mean) / std).astype(np.float32)

    print(f"[Fusion v2] Train={len(X_tr)} | Test={len(X_te)} | Class dist={np.bincount(y).tolist()}")
    params = train_fusion_mlp(X_tr_n, y_tr, h1=32, h2=16, epochs=420, seed=SEED)

    tr_probs = forward(X_tr_n, params)
    te_probs = forward(X_te_n, params)
    tr_pred = np.argmax(tr_probs, axis=1)
    te_pred = np.argmax(te_probs, axis=1)

    tr_acc = float(np.mean(tr_pred == y_tr))
    te_acc = float(np.mean(te_pred == y_te))

    # Quantize Stage-2 Fusion MLP to REAL INT8 and verify FP32 vs INT8 parity
    qparams = quantize_fusion_int8(params, X_tr_n)
    tr_probs_q = forward_int8(X_tr_n, qparams)
    te_probs_q = forward_int8(X_te_n, qparams)
    tr_pred_q = np.argmax(tr_probs_q, axis=1)
    te_pred_q = np.argmax(te_probs_q, axis=1)

    tr_acc_q = float(np.mean(tr_pred_q == y_tr))
    te_acc_q = float(np.mean(te_pred_q == y_te))
    max_prob_diff_q = float(np.max(np.abs(te_probs - te_probs_q)))

    # Evaluate Adaptive Simplex Safety Shield (Escalate-Only) on top of INT8 MLP
    shield_preds = []
    shield_count = 0
    for raw_row, mp in zip(X_te, te_pred_q):
        sp, trig = apply_simplex_safety_shield(raw_row, int(mp))
        shield_preds.append(sp)
        if trig:
            shield_count += 1
    shield_preds = np.array(shield_preds, dtype=np.int64)
    te_acc_shield = float(np.mean(shield_preds == y_te))
    shield_rate = shield_count / float(len(y_te))

    cm_mlp = np.zeros((4, 4), dtype=int)
    cm_shield = np.zeros((4, 4), dtype=int)
    for t, p_m, p_s in zip(y_te, te_pred_q, shield_preds):
        cm_mlp[int(t), int(p_m)] += 1
        cm_shield[int(t), int(p_s)] += 1

    print(f"[Fusion v2] Pure MLP Train Acc : FP32={tr_acc*100:.2f}% | INT8={tr_acc_q*100:.2f}%")
    print(f"[Fusion v2] Pure MLP Test Acc  : FP32={te_acc*100:.2f}% | INT8={te_acc_q*100:.2f}% (max_prob_diff={max_prob_diff_q:.5f})")
    print(f"[Fusion v2] With Safety Shield : Test={te_acc_shield*100:.2f}% | Shield Intervention={shield_count}/{len(y_te)} ({shield_rate*100:.2f}%)")
    print(f"[Fusion v2] Pure INT8 MLP Test Confusion Matrix {CLASSES}:\n{cm_mlp}")
    print(f"[Fusion v2] ML-First + Shield Test Confusion Matrix {CLASSES}:\n{cm_shield}")

    export_header(qparams, mean, std, te_acc, te_acc_q, te_acc_shield, shield_rate)
    print(f"[Fusion v2] Exported REAL INT8 + Simplex Shield C++ header -> {HEADER_PATH}")

    os.makedirs(os.path.dirname(REPORT_PATH), exist_ok=True)
    n_feat, h1 = qparams["W1_q"].shape
    h2 = qparams["W2_q"].shape[1]
    param_count = int(n_feat * h1 + h1 + h1 * h2 + h2 + h2 * 4 + 4)
    report = {
        "model_version": 2,
        "model_architecture": f"Adaptive Simplex ML-First + Life-Safety Shield v2 | REAL INT8 Fusion MLP ({n_feat} -> {h1} -> {h2} -> 4)",
        "quantization": "TFLite Micro Full-Integer INT8 (symmetric per-channel int8 weights [-127,127], asymmetric int8 ReLU activations [-128,127] zp=-128, int32 MACs & biases)",
        "safety_architecture": "Adaptive Simplex / Runtime Assurance v2 (12-D Multi-Horizon 4s+15s Trend + 3s Median Spike Filter + Full Audio Anti-Spoof)",
        "features": FEATURE_NAMES,
        "classes": CLASSES,
        "train_samples": int(len(X_tr)),
        "test_samples": int(len(X_te)),
        "pure_mlp_train_accuracy_fp32": round(tr_acc, 4),
        "pure_mlp_train_accuracy_int8": round(tr_acc_q, 4),
        "pure_mlp_test_accuracy_fp32": round(te_acc, 4),
        "pure_mlp_test_accuracy_int8": round(te_acc_q, 4),
        "int8_vs_fp32_max_prob_diff": round(max_prob_diff_q, 5),
        "simplex_shield_test_accuracy": round(te_acc_shield, 4),
        "shield_intervention_count": int(shield_count),
        "shield_intervention_rate": round(shield_rate, 4),
        "mlp_decision_rate": round(1.0 - shield_rate, 4),
        "pure_mlp_test_confusion_matrix": cm_mlp.tolist(),
        "simplex_shield_test_confusion_matrix": cm_shield.tolist(),
        "param_count": param_count,
        "float32_weights_bytes": int(param_count * 4),
        "int8_weights_bytes": qparams["int8_weights_biases_bytes"],
        "int8_total_bytes_with_scales": qparams["int8_total_bytes"],
        "training_seconds": round(time.time() - t0, 2),
    }
    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"[Fusion v2] Saved evaluation report -> {REPORT_PATH}")


if __name__ == "__main__":
    main()
