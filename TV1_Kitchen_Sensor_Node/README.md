# TV1 — Kitchen Sensor Node & On-device Web Server

Firmware for the **ESP32-S3-DevKitC-1 board in the kitchen area (Member 1 – TV1)** of the project **Gas Leak Monitoring & Fire Alarm System for Rented Rooms**.

## 1. Technology elements implemented

| Code | Element | Implementation in the project |
| :--- | :--- | :--- |
| **T02** | Modbus RS485 sensor | Reads the temperature and resistance of a **PT100 (PTA9B01)** probe over the industrial **Modbus RTU** standard (`Serial2`, `HW-0519` automatic-direction module, automatic Baud rate / Slave ID detection, `CRC-16/MODBUS` error checking, non-blocking state machine). It also reads an **MQ-2/MQ-5** gas sensor through `ADC1` (`GPIO 4`) with a `10kΩ + 22kΩ` voltage divider and a **Moving Average** filter. |
| **T06** | ESP-NOW wireless communication | Sends the binary structure `SensorPacket` (12 bytes, `__attribute__((packed))`) every **1 second** (and immediately, in `< 10ms`, when an emergency button is pressed on the Web page) to the **YoloUNO ESP32-S3 (TV3)**; receives the `AckStatusPacket` (2 bytes) in return to display the real fan / buzzer state. |
| **T07** | On-device Web Server | Creates a local **SoftAP** Wi-Fi network (`WIFI_AP_STA`, fixed to `Channel 1`, synchronised with ESP-NOW) and serves the control interface directly from Flash memory (`PROGMEM`), working 100% independently without Internet access. |

---

## 2. Hardware wiring diagram on the ESP32-S3-DevKitC-1 (Pinout)

> **Important note for the ESP32-S3:** When Wi-Fi and ESP-NOW are used, `ADC2` (`GPIO 11..20`) has a hardware conflict with the RF transceiver. Therefore the analog output (`AO`) of the MQ gas sensor **must** be connected to an `ADC1` pin (`GPIO 1..10`, specifically **`GPIO 4 / ADC1_CH3`**) through a **`10kΩ + 22kΩ`** voltage divider that lowers the `5V` level to a safe range of `<= 3.3V`. The programming cable and the Serial Monitor log connect directly to the **`USB`** port (USB Native CDC).

### 2.1. HW-0519 module & PT100 Modbus RS485 converter PTA9B01 (T02)
| Component | Module pin | ESP32-S3-DevKitC-1 pin / Power | Notes |
| :--- | :--- | :--- | :--- |
| **HW-0519 (RS485)** | `VCC` | `3V3` | Supplies `3.3V` so the logic level is directly compatible with the ESP32-S3 |
| | `GND` | `GND` (`G`) | Common ground with the ESP32-S3 |
| | `TXD` | `GPIO 17` (`U1TXD`) | Sends the Modbus request frame from the ESP32-S3 to the RS485 bus |
| | `RXD` | `GPIO 18` (`U1RXD`) | Receives the response data from the RS485 bus into the ESP32-S3 |
| | `A+` / `B-` | `A+` / `B-` on the **PTA9B01** | Connect `A+` to `A+` and `B-` to `B-` (automatic direction control, no `DE/RE` pin needed) |
| **PTA9B01 (PT100)** | `VIN` | Separate `12V DC (+)` supply | Never connect `12V` to an ESP32-S3 pin |
| | `GND` | Separate `12V DC (-)` supply + ESP32-S3 `GND` | The `GND` must be shared for stable RS485 communication |
| | `P+`, `P-`, `G` | 3-wire PT100 probe | Remove the black jumper next to the green terminal block when using a 3-wire PT100 |

### 2.2. MQ-2 or MQ-5 gas / smoke sensor & status RGB LED
| Component | Module pin | ESP32-S3-DevKitC-1 pin | Notes |
| :--- | :--- | :--- | :--- |
| **MQ-2 / MQ-5** | `AO` (Analog Out) | `10kΩ + 22kΩ` voltage divider -> `GPIO 4` (`ADC1_CH3`) | Compensates for the divider ratio `(10 + 22) / 22` + 10-sample Moving Average filter |
| | `VCC` | `5V0` (or a `5V` supply sharing `GND`) | Provides enough current for the MQ heating element |
| | `GND` | `GND` | Common ground with the ESP32-S3 |
| **Onboard RGB LED** | `RGB@IO48` | `GPIO 48` (built into the board) | Blinking red: Alarm / Yellow: Warning or Mock / Green: Safe / Blue: Waiting for RS485 |

---

## 3. Source code structure

```text
TV1_Kitchen_Sensor_Node/
├── platformio.ini          # Build configuration for the esp32-s3-devkitc-1 board (USB CDC, 115200 baud)
├── include/
│   ├── config.h            # GPIO, Modbus registers, Wi-Fi SoftAP, TV3 MAC, MOCK_MODE configuration
│   ├── protocol.h          # Declaration of SensorPacket (12B), AckStatusPacket (2B) & SystemState
│   ├── sensor_manager.h    # Header for the Modbus RTU RS485 sensor & MQ ADC1 interface
│   ├── espnow_comm.h       # Header for two-way ESP-NOW wireless communication
│   ├── web_server.h        # Header for Wi-Fi SoftAP, mDNS & HTTP Web Server
│   └── web_ui.h            # Minimal HTML/CSS/JS interface stored in Flash (PROGMEM)
├── src/
│   ├── main.cpp            # System initialisation & non-blocking coordination loop (millis)
│   ├── sensor_manager.cpp  # Modbus RTU RS485 (CRC16) + ADC1 Moving Average for the MQ sensor
│   ├── espnow_comm.cpp     # Thread-safe two-way ESP-NOW send / receive (portMUX spinlock)
│   └── web_server.cpp      # Wi-Fi SoftAP + mDNS + JSON REST APIs without dynamic allocation
└── README.md               # Installation, wiring and testing guide
```

---

## 4. Flashing the board & using the On-device Web Server

### Step 1: Check the configuration in `include/config.h`
1. **Real / simulated mode (`MOCK_MODE`)**:
   - `#define MOCK_MODE 0`: Read real data from the RS485 and MQ sensors.
   - `#define MOCK_MODE 1`: Run simulated data to quickly test the Web Server before the sensors are connected (can also be switched on/off with a button on the Web interface or by typing `mock` in the Serial Monitor).
2. **YoloUNO MAC address (`YOLO_UNO_MAC`)**:
   - By default it is set to the broadcast address `{0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF}` so that the YoloUNO (TV3) receives packets even before its MAC is entered.
   - Once the STA MAC address of the TV3 board is known, enter it in `YOLO_UNO_MAC` to enable the MAC-layer hardware acknowledgement (`Unicast ACK`).
   - Also open the TV1 **Serial Monitor (115200 baud)** at start-up to read the `[WIFI] STA MAC TV1` line and send it to the TV3 owner so they can configure the `AckStatusPacket` return path, and agree that both boards use the same **Wi-Fi Channel 1**.

### Step 2: Build and upload the code (PlatformIO)
```bash
pio run
pio run -t upload
pio device monitor -b 115200
```

### Step 3: Connect a phone / computer to the Web Server
1. Open the Wi-Fi settings on a phone or laptop and connect to the network:
   - **SSID:** `TV1_Kitchen_Node`
   - **Password:** `12345678`
2. Open a browser (Chrome / Safari / Edge) and go to:
   - `http://192.168.4.1` (or `http://kitchen.local`)
3. On the Web interface you can:
   - Watch, in real time (updated every 1 second), the **kitchen temperature (°C)** and the **gas concentration (ppm)**.
   - Follow the **real actuator status** (`Exhaust fan`, `Buzzer`) reported back by the YoloUNO (TV3).
   - Press **Force Fan ON** (`cmd_force_fan`) or **Mute False Alarm** (`cmd_mute_buzzer`) — the command is pushed instantly over ESP-NOW to TV3 with a latency of `< 10ms`.

---

## 5. API documentation & quick test commands

### HTTP endpoints of the Web Server (`Port 80`)
- `GET /` — Returns the control interface page from `PROGMEM`.
- `GET /api/status` — Returns a JSON string with all sensor data, the fan / buzzer state and ESP-NOW packet statistics.
- `POST /api/control?action=<command>` — Executes a control command immediately:
  - `action=toggle_fan` : Toggles the force-fan-on command (`cmd_force_fan`).
  - `action=toggle_mute` : Toggles the mute-false-alarm command (`cmd_mute_buzzer`).
  - `action=reset` : Returns both intervention commands to Automatic mode (`false`).
  - `action=toggle_mock` : Quickly switches the sensor simulation mode on/off.
  - `action=toggle_mock_alarm` : Simulates a high gas leak (`> 400 ppm`) to test the red alarm interface.
  - Direct assignment is also supported: `/api/control?force_fan=1&mute_buzzer=0`.
- `GET /health` — Checks that the node is alive (`{"ok":true}`).

### Test commands through the Serial Monitor (`115200 baud`)
Type the following keywords directly into the Serial Monitor window and press Enter:
- `status` : Immediately prints the sensor values (temperature, PT100 resistance, gas PPM, mV) and the ESP-NOW counters.
- `scan` : Re-runs the automatic Baud rate and Slave ID scan of the `PTA9B01` PT100 module.
- `mac` : Shows the STA MAC address of TV1 and the IP address of the Web Server.
- `mock` : Switches the sensor simulation mode on/off.
- `alarm` : Simulates a gas leak above the red alarm threshold (`> 300 ppm`).
- `fan` / `mute` / `reset` : Quickly tests the control commands sent to TV3.
