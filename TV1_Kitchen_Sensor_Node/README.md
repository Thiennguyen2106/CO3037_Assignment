# TV1 — Kitchen Sensor Node & On-device Web Server

Firmware cho **Mạch ESP32-S3-DevKitC-1 tại khu vực bếp (Thành viên 1 - TV1)** thuộc đề tài **Hệ thống Giám sát Rò rỉ Khí Gas & Báo cháy Phòng trọ**.

## 1. Các hạng mục công nghệ đảm nhiệm

| Mã | Hạng mục | Mô tả hiện thực trong dự án |
| :--- | :--- | :--- |
| **T02** | Cảm biến Modbus RS485 | Đọc nhiệt độ & điện trở đầu dò **PT100 (PTA9B01)** qua chuẩn công nghiệp **Modbus RTU** (`Serial2`, module tự động đảo chiều `HW-0519`, tự động dò Baud/Slave ID, kiểm tra lỗi `CRC-16/MODBUS`, máy trạng thái non-blocking) kết hợp đọc cảm biến khí gas **MQ-2/MQ-5** qua `ADC1` (`GPIO 4`) kèm cầu phân áp `10kΩ + 22kΩ` và bộ lọc **Moving Average**. |
| **T06** | Giao tiếp không dây ESP-NOW | Truyền cấu trúc nhị phân `SensorPacket` (12 bytes, `__attribute__((packed))`) định kỳ **1 giây/lần** (và gửi tức thời `< 10ms` ngay khi bấm nút khẩn cấp trên Web) sang **YoloUNO ESP32-S3 (TV3)**; nhận ngược gói `AckStatusPacket` (2 bytes) để hiển thị trạng thái quạt/còi thực tế. |
| **T07** | On-device Web Server | Phát mạng Wi-Fi cục bộ **SoftAP** (`WIFI_AP_STA`, cố định `Channel 1` đồng bộ với ESP-NOW), phục vụ trang giao diện điều khiển trực tiếp từ bộ nhớ Flash (`PROGMEM`), hoạt động 100% độc lập không cần Internet. |

---

## 2. Sơ đồ đấu nối phần cứng trên ESP32-S3-DevKitC-1 (Pinout)

> **Lưu ý quan trọng trên ESP32-S3:** Khi sử dụng Wi-Fi và ESP-NOW, bộ `ADC2` (`GPIO 11..20`) bị xung đột phần cứng với bộ thu phát RF. Do đó chân tín hiệu tương tự (`AO`) của cảm biến khí gas MQ **bắt buộc** nối vào nhóm chân `ADC1` (`GPIO 1..10`, cụ thể là **`GPIO 4 / ADC1_CH3`**) qua cầu phân áp **`10kΩ + 22kΩ`** để hạ mức áp `5V` xuống vùng an toàn `<= 3.3V`. Cáp nạp và xem log Serial Monitor cắm trực tiếp vào cổng **`USB`** (USB Native CDC).

### 2.1. Module HW-0519 & Bộ chuyển đổi PT100 Modbus RS485 PTA9B01 (T02)
| Linh kiện | Chân Module | Chân ESP32-S3-DevKitC-1 / Nguồn | Ghi chú |
| :--- | :--- | :--- | :--- |
| **HW-0519 (RS485)** | `VCC` | `3V3` | Cấp `3.3V` để mức logic tương thích trực tiếp với ESP32-S3 |
| | `GND` | `GND` (`G`) | Chung mass `GND` với ESP32-S3 |
| | `TXD` | `GPIO 17` (`U1TXD`) | Truyền frame hỏi Modbus từ ESP32-S3 ra bus RS485 |
| | `RXD` | `GPIO 18` (`U1RXD`) | Nhận dữ liệu phản hồi từ bus RS485 về ESP32-S3 |
| | `A+` / `B-` | `A+` / `B-` trên **PTA9B01** | Đấu thẳng `A+` với `A+`, `B-` với `B-` (tự động đảo chiều, không cần chân `DE/RE`) |
| **PTA9B01 (PT100)** | `VIN` | Nguồn rời `12V DC (+)` | Tuyệt đối không đưa `12V` vào chân ESP32-S3 |
| | `GND` | Nguồn rời `12V DC (-)` + `GND` ESP32-S3 | Bắt buộc nối chung `GND` để truyền RS485 ổn định |
| | `P+`, `P-`, `G` | Đầu dò PT100 3 dây | Tháo jumper đen cạnh domino xanh khi dùng PT100 3 dây |

### 2.2. Cảm biến khí Gas / Khói MQ-2 hoặc MQ-5 & LED RGB trạng thái
| Linh kiện | Chân Module | Chân ESP32-S3-DevKitC-1 | Ghi chú |
| :--- | :--- | :--- | :--- |
| **MQ-2 / MQ-5** | `AO` (Analog Out) | Cầu phân áp `10kΩ + 22kΩ` -> `GPIO 4` (`ADC1_CH3`) | Bù hệ số phân áp `(10 + 22) / 22` + lọc Moving Average 10 mẫu |
| | `VCC` | `5V0` (hoặc nguồn `5V` chung `GND`) | Cấp đủ dòng đốt nóng điện trở sưởi của MQ |
| | `GND` | `GND` | Nối chung `GND` với ESP32-S3 |
| **Onboard RGB LED** | `RGB@IO48` | `GPIO 48` (tích hợp trên mạch) | Đỏ nháy: Báo động | Vàng: Cảnh báo/Mock | Xanh lá: An toàn | Xanh dương: Chờ RS485 |

---

## 3. Cấu trúc thư mục mã nguồn

```text
TV1_Kitchen_Sensor_Node/
├── platformio.ini          # Cấu hình build board esp32-s3-devkitc-1 (USB CDC, 115200 baud)
├── include/
│   ├── config.h            # Cấu hình GPIO, thanh ghi Modbus, Wi-Fi SoftAP, MAC TV3, MOCK_MODE
│   ├── protocol.h          # Khai báo SensorPacket (12B), AckStatusPacket (2B) & SystemState
│   ├── sensor_manager.h    # Header giao tiếp cảm biến Modbus RTU RS485 & MQ ADC1
│   ├── espnow_comm.h       # Header giao tiếp không dây ESP-NOW 2 chiều
│   ├── web_server.h        # Header Wi-Fi SoftAP, mDNS & HTTP Web Server
│   └── web_ui.h            # Giao diện HTML/CSS/JS tối giản lưu trong Flash (PROGMEM)
├── src/
│   ├── main.cpp            # Khởi tạo hệ thống & vòng lặp điều phối non-blocking (millis)
│   ├── sensor_manager.cpp  # Modbus RTU RS485 (CRC16) + Moving Average ADC1 cho MQ
│   ├── espnow_comm.cpp     # Truyền nhận ESP-NOW 2 chiều an toàn đa nhân (portMUX spinlock)
│   └── web_server.cpp      # Wi-Fi SoftAP + mDNS + các REST API JSON không cấp phát động
└── README.md               # Tài liệu hướng dẫn cài đặt, đấu dây và kiểm thử
```

---

## 4. Hướng dẫn nạp mạch & Sử dụng On-device Web Server

### Bước 1: Kiểm tra cấu hình trong `include/config.h`
1. **Chế độ chạy thật / giả lập (`MOCK_MODE`)**:
   - `#define MOCK_MODE 0`: Đọc dữ liệu thật từ cảm biến RS485 và MQ.
   - `#define MOCK_MODE 1`: Chạy dữ liệu giả lập để kiểm thử nhanh Web Server khi chưa cắm cảm biến (cũng có thể bật/tắt trực tiếp bằng nút trên giao diện Web hoặc gõ `mock` trong Serial Monitor).
2. **Địa chỉ MAC của YoloUNO (`YOLO_UNO_MAC`)**:
   - Mặc định đang để địa chỉ quảng bá `{0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF}` để YoloUNO (TV3) nhận gói tin ngay cả khi chưa nhập MAC.
   - Khi có địa chỉ STA MAC của mạch TV3, điền vào `YOLO_UNO_MAC` để kích hoạt cơ chế báo nhận phần cứng tầng MAC (`Unicast ACK`).
   - Đồng thời mở **Serial Monitor (115200 baud)** của TV1 lúc khởi động để lấy dòng `[WIFI] STA MAC TV1` gửi cho bạn phụ trách TV3 cấu hình chiều phản hồi `AckStatusPacket`, và thống nhất cả 2 mạch dùng chung **Wi-Fi Channel 1**.

### Bước 2: Biên dịch và nạp code (PlatformIO)
```bash
pio run
pio run -t upload
pio device monitor -b 115200
```

### Bước 3: Kết nối điện thoại / máy tính vào Web Server
1. Mở cài đặt Wi-Fi trên điện thoại hoặc laptop, kết nối vào mạng:
   - **SSID:** `TV1_Kitchen_Node`
   - **Mật khẩu:** `12345678`
2. Mở trình duyệt (Chrome / Safari / Edge) và truy cập:
   - `http://192.168.4.1` (hoặc `http://kitchen.local`)
3. Trên giao diện Web, bạn có thể:
   - Quan sát thời gian thực (cập nhật mỗi 1 giây) **Nhiệt độ khu vực bếp (°C)** và **Nồng độ khí Gas (ppm)**.
   - Theo dõi **Trạng thái chấp hành thực tế** (`Quạt hút`, `Còi Buzzer`) phản hồi từ YoloUNO (TV3).
   - Bấm nút **Ép Bật Quạt Hút** (`cmd_force_fan`) hoặc **Ngắt Còi Báo Nhầm** (`cmd_mute_buzzer`) — lệnh được đẩy tức thời qua sóng ESP-NOW sang TV3 với độ trễ `< 10ms`.

---

## 5. Tài liệu API & Lệnh kiểm thử nhanh

### Các Endpoint HTTP trên Web Server (`Port 80`)
- `GET /` — Trả về trang giao diện điều khiển từ bộ nhớ `PROGMEM`.
- `GET /api/status` — Trả về chuỗi JSON toàn bộ số liệu cảm biến, trạng thái quạt/còi và thống kê gói tin ESP-NOW.
- `POST /api/control?action=<lenh>` — Thực thi lệnh điều khiển tức thời:
  - `action=toggle_fan` : Đảo trạng thái lệnh ép bật quạt hút (`cmd_force_fan`).
  - `action=toggle_mute` : Đảo trạng thái lệnh tắt còi báo nhầm (`cmd_mute_buzzer`).
  - `action=reset` : Đưa cả hai lệnh can thiệp về chế độ Tự động (`false`).
  - `action=toggle_mock` : Bật/tắt nhanh chế độ giả lập cảm biến.
  - `action=toggle_mock_alarm` : Giả lập tình huống rò rỉ khí gas cao (`> 400 ppm`) để kiểm thử giao diện báo động đỏ.
  - Cũng hỗ trợ gán trực tiếp: `/api/control?force_fan=1&mute_buzzer=0`.
- `GET /health` — Kiểm tra trạng thái sống của node (`{"ok":true}`).

### Các lệnh kiểm thử qua Serial Monitor (`115200 baud`)
Gõ trực tiếp các từ khóa sau vào cửa sổ Serial Monitor và nhấn Enter:
- `status` : In ngay thông số cảm biến (Nhiệt độ, Điện trở PT100, Gas PPM, mV) và bộ đếm ESP-NOW.
- `scan` : Quét lại tự động Baud rate và Slave ID của module PT100 `PTA9B01`.
- `mac` : Xem địa chỉ STA MAC của TV1 và địa chỉ IP của Web Server.
- `mock` : Bật/tắt chế độ giả lập cảm biến.
- `alarm` : Giả lập kịch bản rò rỉ khí gas vượt ngưỡng báo động đỏ (`> 300 ppm`).
- `fan` / `mute` / `reset` : Thử nghiệm nhanh các lệnh điều khiển gửi sang TV3.
