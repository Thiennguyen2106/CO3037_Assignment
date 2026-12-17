#pragma once

#include <Arduino.h>

// ============================================================================
// 1. CHẾ ĐỘ CHẠY THỬ (MOCK MODE)
// ============================================================================
// Đặt = 1 để giả lập số liệu Nhiệt độ & Gas khi muốn test Web Server trước khi cắm cảm biến.
// Đặt = 0 để đọc dữ liệu thật từ phần cứng (MAX485 Modbus + Cảm biến khí Gas MQ).
// (Ngoài ra có thể bật/tắt nhanh trực tiếp trên giao diện Web hoặc qua cổng Serial)
#define MOCK_MODE               0

// ============================================================================
// 2. CẤU HÌNH MẠNG WI-FI SOFTAP & KÊNH SÓNG ESP-NOW (T06 & T07)
// ============================================================================
// Lưu ý quan trọng: ESP-NOW và Wi-Fi SoftAP dùng chung bộ thu phát RF 2.4GHz.
// Phải giữ cố định WIFI_CHANNEL trùng với kênh Wi-Fi/ESP-NOW của mạch YoloUNO (TV3).
#define WIFI_AP_SSID            "TV1_Kitchen_Node"
#define WIFI_AP_PASS            "12345678"      // Tối thiểu 8 ký tự (để "" nếu muốn Wi-Fi không mật khẩu)
#define WIFI_CHANNEL            1               // Kênh cố định 1 (đồng bộ với TV3)
#define WIFI_MAX_CLIENTS        4
#define MDNS_HOSTNAME           "kitchen"       // Truy cập http://192.168.4.1 hoặc http://kitchen.local
#define WEB_SERVER_PORT         80

// Địa chỉ MAC Wi-Fi STA của mạch Master YoloUNO ESP32-S3 (TV3).
// - Mặc định để Broadcast {0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF} để TV3 nhận được gói tin ngay cả khi chưa điền MAC.
// - Khi đã biết MAC của YoloUNO, hãy thay bằng MAC thực tế (VD: {0x30, 0xAE, 0xA4, 0x12, 0x34, 0x56})
//   để có xác nhận truyền gói phần cứng (Unicast MAC ACK).
static const uint8_t YOLO_UNO_MAC[6] = {0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF};

// ============================================================================
// 3. CẤU HÌNH PHẦN CỨNG ESP32-S3-DEVKITC-1 & MODBUS RS485 - PTA9B01 (T02)
// ============================================================================
#define BOARD_NAME_STR          "ESP32-S3-DevKitC-1"
#define LED_BUILTIN_PIN         48              // LED RGB địa chỉ tích hợp trên mạch (RGB@IO48)

// Giao tiếp RS485 qua module tự động đảo chiều HW-0519 (không cần chân DE/RE)
#define RS485_TX_PIN            17              // GPIO17 (U1TXD) -> nối vào chân TXD của module HW-0519
#define RS485_RX_PIN            18              // GPIO18 (U1RXD) -> nối vào chân RXD của module HW-0519
#define RS485_BAUD              9600            // Tốc độ baud mặc định của PTA9B01 (9600 8N1)

#define MODBUS_SLAVE_ID         0x01            // Địa chỉ Slave mặc định của module PT100 PTA9B01
#define MODBUS_BROADCAST_ID     0xFF            // Địa chỉ Broadcast dùng để tự động dò Baud & Slave ID
#define MODBUS_FUNC_CODE        0x03            // 0x03: Read Holding Registers
#define PTA9B01_REG_TEMP        0x0000          // Thanh ghi nhiệt độ (0x0000, 0.1 °C) & điện trở PT100 (0x0001, 0.1 Ohm)
#define PTA9B01_REG_STATION_ID  0x0002          // Thanh ghi chứa địa chỉ Slave ID hiện tại của PTA9B01
#define MODBUS_TEMP_SCALE       0.1f            // Hệ số quy đổi (VD: thanh ghi trả về 335 -> 33.5 °C)
#define MODBUS_POLL_MS          500             // Chu kỳ hỏi dữ liệu Modbus non-blocking (ms)
#define MODBUS_TIMEOUT_MS       250             // Thời gian chờ phản hồi tối đa cho PTA9B01 (non-blocking, ms)

// ============================================================================
// 4. CẤU HÌNH CẢM BIẾN KHÍ GAS / KHÓI MQ-2 / MQ-5 (ADC1 TRÊN ESP32-S3)
// ============================================================================
// Lưu ý kỹ thuật ESP32-S3: BẮT BUỘC dùng chân thuộc bộ ADC1 (GPIO 1..10) vì ADC2 (GPIO 11..20) xung đột với Wi-Fi!
#define MQ_ADC_PIN              4               // GPIO4 (ADC1_CH3) -> đọc tín hiệu AO của MQ sau cầu phân áp
#define MQ_SAMPLE_MS            100             // Chu kỳ lấy mẫu ADC (100ms -> 10 mẫu/giây)
#define MQ_MA_WINDOW            10              // Cửa sổ lọc trung bình trượt (Moving Average 10 mẫu)

// Thông số cầu phân áp (10k + 22k) và quy đổi điện áp sang nồng độ PPM (đã hiệu chỉnh thực tế)
#define MQ_VOLTAGE_DIVIDER      ((10.0f + 22.0f) / 22.0f)  // Bù cầu phân áp 10kΩ / 22kΩ từ chân AO (5V) vào GPIO4
#define MQ_CLEAN_AIR_V          0.60f           // Điện áp AO nền tham chiếu ở không khí sạch (V)
#define MQ_MAX_PPM              5000            // Giới hạn trần hiển thị nồng độ khí gas (ppm)

// ============================================================================
// 5. NGƯỠNG CẢNH BÁO HIỂN THỊ TRÊN WEB SERVER & CHU KỲ HỆ THỐNG
// ============================================================================
#define GAS_WARNING_PPM         200             // Ngưỡng cảnh báo sớm trên giao diện Web (ppm)
#define GAS_DANGER_PPM          300             // Ngưỡng báo động đỏ (đồng bộ với RuleChain T12 > 300 ppm)
#define TEMP_WARNING_C          45.0f           // Ngưỡng nhiệt độ bếp cao (°C)
#define TEMP_DANGER_C           60.0f           // Ngưỡng nhiệt độ nguy hiểm (°C)

#define ESPNOW_SEND_INTERVAL_MS 1000            // Định kỳ bắn gói SensorPacket sang TV3 (1 giây/lần)
#define TV3_ACK_TIMEOUT_MS      3500            // Quá 3.5s không nhận AckStatusPacket thì báo mất kết nối TV3
#define SERIAL_LOG_INTERVAL_MS  2000            // Chu kỳ in thông số debug ra cổng Serial (ms)
