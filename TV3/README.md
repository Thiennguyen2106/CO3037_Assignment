# TV3 — Master Node (BLE Presence, Edge TinyML Audio & Sensor Fusion, Actuators)

Firmware and offline TinyML training pipeline for the **Master Node (Member 3 – TV3)** of the **Smart Dorm Kitchen Safety & Gas Leak Monitor** project, supporting both **OhStem Yolo:UNO (ESP32-S3)** and **ESP32-S3-WROOM-1 N16R8**.

---

## 1. Technology Elements Implemented

| Code | Element | Implementation |
| :--- | :--- | :--- |
| **T03** | BLE Resident Presence | Continuous background BLE scanning with configurable RSSI threshold (`-68 dBm` default), MAC prefix / device name filtering, and presence TTL (`8000 ms`). |
| **T04** | Edge TinyML (2-Stage INT8) | **Stage 1 (`yolo_uno_audio_model.h`):** Real-time 16 kHz I2S DMA audio capture (INMP441), 40-feature MFE extraction, RMS noise gate, and INT8 classification (`normal`, `gas_hissing`, `smoke_alarm`).<br>**Stage 2 (`safety_fusion_model.h` + `safety_controller.h`):** 12-feature multimodal sensor fusion across temperature, gas, BLE presence, audio probabilities, and 16-second trends (with Median-3s spike filtering + Adaptive Simplex HA Safety Shield) -> 4 states (`SAFE`, `SUSPECT`, `WARNING`, `CRITICAL`). |
| **T05** | Hardware Actuators | Drives the **SUNON 5V Exhaust Fan** via **MKE-M06 MOSFET** (Active-HIGH) and **MKE-M03 Active Buzzer** (Active-HIGH `digitalWrite`, no `tone()`). |
| **T06** | ESP-NOW & Serial Gateway | Receives binary `SensorPacket` (12B) from **TV1** on Wi-Fi Channel 1, auto-learns TV1 MAC and replies with `AckStatusPacket` (2B); streams 2-way NDJSON telemetry/commands (`115200` baud) with **TV2 Gateway**. |

---

## 2. Directory Structure

```text
TV3/
├── firmware/                              # PlatformIO project (ESP32-S3 / OhStem Yolo:UNO)
│   ├── platformio.ini                     # Build envs: esp32s3_n16r8 (default) & yolo_uno
│   ├── include/
│   │   ├── yolo_uno_audio_model.h         # Stage 1 INT8 Audio TinyML model header
│   │   ├── safety_fusion_model.h          # Stage 2 INT8 Multimodal Sensor Fusion model header
│   │   └── safety_controller.h            # Actuator controller + Adaptive Simplex HA Safety Shield
│   └── src/
│       └── main.cpp                       # Master Node firmware (FreeRTOS tasks, BLE, I2S, ESP-NOW, Serial)
├── tinyml/                                # Offline Python TinyML pipeline & host C++ verifier
│   ├── fetch_extra_audio.py               # Downloads real audio clips (ESC-50, FSD50K)
│   ├── prepare_audio.py                   # 16 kHz preprocessing, filtering & train/test split
│   ├── train_tinyml.py                    # Trains Stage 1 Audio model -> firmware/include/yolo_uno_audio_model.h
│   ├── train_sensor_fusion.py             # Trains Stage 2 Fusion model -> firmware/include/safety_fusion_model.h
│   ├── virtual_esp32s3_runner.cpp         # Host C++ bit-exact INT8 verification runner
│   └── dataset_sources_log.md             # Real audio dataset sources & licenses log
├── .gitignore                             # Ignores .pio/, downloaded WAV datasets & compiled binaries
└── README.md
```

> **Shared ESP-NOW Protocol (`protocol.h`):**  
> `firmware/platformio.ini` references `../../TV1_Kitchen_Sensor_Node/include` directly via `-I../../TV1_Kitchen_Sensor_Node/include`, so `firmware/src/main.cpp` includes TV1's canonical `protocol.h` (`SensorPacket` 12B & `AckStatusPacket` 2B) without duplicating the header.

---

## 3. Hardware Pinout

### 3.1. OhStem Yolo:UNO (`env:yolo_uno`)
| Module | Signal | Yolo:UNO Pin (GPIO) | Power / Notes |
| :--- | :--- | :--- | :--- |
| **MKE-M06 MOSFET (Fan)** | `SIG` | `D5` (`GPIO 8`) | Active-HIGH (`HIGH` = ON); `5V` + `GND` |
| **MKE-M03 Active Buzzer** | `SIG` | `D6` (`GPIO 9`) | Active-HIGH `digitalWrite` only (no `tone()`); `5V` + `GND` |
| **INMP441 I2S Mic** | `SCK` / `WS` / `SD` | `D7` (`GPIO 10`) / `D8` (`GPIO 17`) / `D9` (`GPIO 18`) | **`VDD` MUST be `3V3` (never `5V`)**; `L/R` -> `GND` (Left channel) |
| **Onboard BLE LED** | `D13` | `GPIO 48` | Built-in indicator LED |

### 3.2. ESP32-S3-WROOM-1 N16R8 (`env:esp32s3_n16r8`)
| Module | Signal | GPIO | Power / Notes |
| :--- | :--- | :--- | :--- |
| **MKE-M06 MOSFET (Fan)** | `SIG` | `GPIO 4` | Active-HIGH (`HIGH` = ON) |
| **MKE-M03 Active Buzzer** | `SIG` | `GPIO 5` | Active-HIGH `digitalWrite` only |
| **INMP441 I2S Mic** | `WS` / `SCK` / `SD` | `GPIO 15` / `GPIO 16` / `GPIO 17` | **`VDD` = `3V3`**; `L/R` -> `GND` |

---

## 4. Building & Flashing Firmware (PlatformIO)

```powershell
cd TV3/firmware

# Build & upload for OhStem Yolo:UNO
pio run -e yolo_uno
pio run -e yolo_uno -t upload

# Or build & upload for ESP32-S3-WROOM-1 N16R8 (default)
pio run -e esp32s3_n16r8
pio run -e esp32s3_n16r8 -t upload

# Open Serial Monitor (115200 baud)
pio device monitor -b 115200
```

---

## 5. Offline TinyML Training & Verification Pipeline

Raw `.wav` audio files (~240 MB) are excluded from Git and can be reproduced locally from public datasets (see `tinyml/dataset_sources_log.md`):

```powershell
cd TV3/tinyml

# 1. Fetch & preprocess real audio datasets (ESC-50, FSD50K)
python fetch_extra_audio.py
python prepare_audio.py

# 2. Train Stage 1 Audio TinyML -> exports ../firmware/include/yolo_uno_audio_model.h
python train_tinyml.py

# 3. Train Stage 2 Sensor Fusion v2 -> exports ../firmware/include/safety_fusion_model.h
python train_sensor_fusion.py

# 4. (Optional) Compile & run bit-exact C++ host verification
g++ -O2 -std=c++17 -I../firmware/include virtual_esp32s3_runner.cpp -o virtual_esp32s3_runner.exe
.\virtual_esp32s3_runner.exe
```

---

## 6. Communication Protocol Summary

### 6.1. TV1 <-> TV3 (ESP-NOW, Wi-Fi Channel 1)
- Uses `TV1_Kitchen_Sensor_Node/include/protocol.h` directly (`SensorPacket` = 12 bytes, `AckStatusPacket` = 2 bytes).
- Watchdog timeout: `3500 ms` (marks `"tv1_online": false` if TV1 stops sending).
- Invalid RS485 temperature sentinel (`-99.9f`): sets `"temp_valid": false` and falls back to neutral `29.5°C` for fusion safety.

### 6.2. TV3 <-> TV2 Gateway (USB Serial NDJSON, `115200` baud)
- **Telemetry (TV3 -> TV2, ~1 Hz and on state changes):**
  ```json
  {"temp":33.5,"temp_valid":true,"gas":145,"ble_present":true,"audio_event":"normal","status":"SAFE","fan_state":false,"buzzer_state":false,"tv1_online":true,"pkt_id":101,"d_gas":0.0,"d_temp":0.0,"audio_gas_prob":0.01,"audio_smoke_prob":0.00}
  ```
- **Commands (TV2 -> TV3, newline-terminated):**
  - JSON: `{"cmd_fan":true,"cmd_buzzer":false}` (supports `true`/`false`, `1`/`0`, `"auto"`)
  - Short commands: `CMD:FAN_ON`, `CMD:FAN_OFF`, `CMD:FAN_AUTO`, `CMD:MUTE`, `CMD:UNMUTE`, `CMD:PING`, `CMD:INFO`, `CMD:ESPNOW_RESET`
