# Nguyenpart — Phần việc Thành viên 3 (Master Node: BLE, TinyML Audio & Sensor Fusion, Điều khiển Quạt/Còi)

> **Lưu ý tổ chức thư mục tạm thời (trên nhánh `main`):**  
> Toàn bộ mã nguồn, mô hình TinyML, script huấn luyện/kiểm thử, công cụ mô phỏng và tài liệu lắp mạch của **Thành viên 3 (Nguyên)** hiện đang được **tạm thời gom vào thư mục `Nguyenpart/`** trước để đồng bộ lên repo. Khi cả nhóm tiến hành **tái cấu trúc lại cây thư mục chung của dự án**, các phần trong thư mục này sẽ được tách và sắp xếp lại vào đúng vị trí chuẩn sau.

---

## ⚠️ Lưu ý quan trọng: Chưa đưa các file cấu hình / giao thức chung (`config.h`, `protocol.h`, `*.json`)

Thư mục `Nguyenpart/` **cố tình KHÔNG đưa vào** các file sau:
- `config.h` (cấu hình Wi-Fi channel, địa chỉ MAC, ngưỡng cảm biến)
- `protocol.h` (struct nhị phân ESP-NOW dùng chung: `SensorPacket`, `AckStatusPacket`)
- Các file `.json` (ví dụ: `dashboard*.json` của CoreIOT, `diagram.json` của Wokwi, các file báo cáo/manifest JSON)

### Lý do & việc nhóm cần chốt
- Cả nhóm cần **thống nhất và chốt trước xem file giao thức / cấu hình dùng chung sẽ lấy làm chuẩn từ file của thành viên nào** (ví dụ: chốt 1 bản duy nhất cho `protocol.h` và `config.h` giữa **TV1 ↔ TV3** qua ESP-NOW, cũng như thống nhất cấu hình/schema JSON giữa **TV3 ↔ TV2** và dashboard CoreIOT), sau đó mới đặt vào thư mục dùng chung (ví dụ `shared/` hoặc `include/`) khi tái cấu trúc repo để tránh trùng lặp và lệch phiên bản giữa các nhánh.
- **Lưu ý khi build firmware TV3:** File `source/src/main.cpp` hiện có dòng `#include "protocol.h"`. Sau khi nhóm chốt file `protocol.h` dùng chung, chỉ cần đặt/trỏ đường dẫn tới file `protocol.h` đã thống nhất vào `source/` là có thể biên dịch PlatformIO bình thường.

---

## Cấu trúc thư mục hiện có trong `Nguyenpart/`

### 1. `source/` — Mã nguồn chính (Firmware TinyML C/C++ & Pipeline dữ liệu/huấn luyện)
**Firmware Master Node & Mô hình TinyML C/C++ (ESP32-S3 / OhStem Yolo:UNO):**
- `source/platformio.ini` — Cấu hình PlatformIO cho 2 bo mục tiêu: `env:esp32s3_n16r8` và `env:yolo_uno`.
- `source/src/main.cpp` — Firmware chính của TV3 (quét BLE T03, thu âm I2S INMP441 + suy luận TinyML T04, điều khiển MOSFET quạt & Active Buzzer T05, nhận/gửi ESP-NOW với TV1, truyền/nhận Serial NDJSON với TV2).
- `source/yolo_uno_audio_model.h` — Mô hình TinyML Tầng 1 (INT8 Audio Classification: `normal`, `gas_hissing`, `smoke_alarm`).
- `source/safety_fusion_model.h` — Mô hình TinyML Tầng 2 (INT8 Multimodal Sensor Fusion 12 đặc trưng -> 4 trạng thái `SAFE / SUSPECT / WARNING / CRITICAL`).
- `source/safety_controller.h` — Bộ điều khiển chấp hành + lớp chốt chặn an toàn Adaptive Simplex HA Safety Shield.
- `source/virtual_esp32s3_runner.cpp` — Mã nguồn C++ chạy kiểm chứng mô hình INT8 bit-for-bit trên PC trước khi nạp mạch.

**Pipeline chuẩn bị dữ liệu & huấn luyện TinyML (Python):**
- `source/fetch_extra_audio.py` — Script tải nguồn dữ liệu âm thanh thật (ESC-50, FSD50K).
- `source/prepare_audio.py` — Script tiền xử lý, chuẩn hóa và tăng cường dữ liệu âm thanh 16 kHz.
- `source/train_tinyml.py` — Huấn luyện mô hình Audio TinyML và xuất header `yolo_uno_audio_model.h`.
- `source/train_sensor_fusion.py` — Huấn luyện mô hình Sensor Fusion v2 và xuất header `safety_fusion_model.h`.
- `source/dataset_sources_log.md` — Ghi chép nguồn dữ liệu & bản quyền dataset âm thanh (dữ liệu `.wav` gốc dung lượng lớn ~240 MB không đưa lên Git, có thể tái tạo bằng `fetch_extra_audio.py` và `prepare_audio.py`).

### 2. `support project/` — Phần hỗ trợ tùy chọn (Hướng dẫn lắp mạch, kịch bản test & công cụ mô phỏng/kiểm thử)
> Thư mục này **chỉ mang tính tùy chọn/hướng dẫn hỗ trợ** (không bắt buộc để build firmware chính trong `source/`).

**Kiểm thử, giả lập & tài liệu giao thức phía TV3:**
- `support project/protocol_integration/GIAO_THUC_TV3_HUONG_DAN.md` — Mô tả chi tiết đặc tả giao tiếp phía TV3 (ESP-NOW & USB Serial 115200 baud) để nhóm đối chiếu khi chốt chuẩn chung.
- `support project/protocol_integration/test_tv3_protocol.py` — Bộ kiểm thử tự động giao thức trực tiếp trên bo Yolo:UNO / ESP32-S3.
- `support project/protocol_integration/tv2_serial_gateway_client.py` — Module Python tham chiếu phía TV3 để kiểm thử kết nối Serial với Gateway TV2.
- `support project/run_live_demo_debug.py` + `support project/sensor_timeline_debug.csv` — Công cụ chạy demo theo kịch bản chuỗi thời gian và theo dõi log debug.
- `support project/tv1_sensor_simulator.py` — Công cụ web giả lập gói cảm biến TV1 để test độc lập bo TV3.
- `support project/chay_demo_debug.bat`, `support project/kiem_tra_giao_thuc_tv3.bat`, `support project/mo_gia_lap_cam_bien.bat` — Script chạy nhanh trên Windows.

**Tài liệu phần cứng & kịch bản kiểm thử TV3:**
- `support project/so-do-noi-chan-yolouno-tv3.png` — Sơ đồ nối chân trên OhStem Yolo:UNO.
- `support project/so-do-breadboard-830-esp32s3-tv3.png` — Sơ đồ cắm mạch trên breadboard 830 lỗ cho ESP32-S3.
- `support project/HUONG_DAN_MO_PHONG_VA_LAP_MACH_THUC_TE_YOLOUNO.txt` — Hướng dẫn lắp mạch thực tế và kiểm tra phần cứng TV3.
- `support project/Chi tiết cách setup với tv 1 và tv3.txt` — Hướng dẫn ghép nối và kiểm thử giữa TV1 và TV3.
- `support project/Kịch bản test.txt` — Kịch bản kiểm thử TinyML Fusion v2 (4 trạng thái & lọc xung nhiễu).
- `support project/Tổng hợp cân chuẩn bị.txt` — Checklist linh kiện và lưu ý an toàn điện áp 3.3V / 5V của TV3.
