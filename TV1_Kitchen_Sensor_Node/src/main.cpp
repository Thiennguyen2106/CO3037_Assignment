#include <Arduino.h>
#include <WiFi.h>

#include "config.h"
#include "protocol.h"
#include "sensor_manager.h"
#include "espnow_comm.h"
#include "web_server.h"

namespace {

SystemState g_state = {};
uint32_t g_lastSerialLogMs = 0;

void printSerialStatus() {
    if (g_state.temp_valid) {
        Serial.printf(
            "[TV1%s] Pkt#%lu | Temp: %.1f C (%.1f Ohm) | Gas: %u ppm (GPIO4:%u mV, AO:%u mV) | Cmd[Fan:%d, Mute:%d] | TV3[%s, Fan:%d, Buz:%d] | TX(ok:%lu/err:%lu)\n",
            g_state.mock_mode ? "-MOCK" : "",
            static_cast<unsigned long>(g_state.packet_id),
            g_state.temperature,
            g_state.pt100_ohm,
            static_cast<unsigned int>(g_state.gas_ppm),
            static_cast<unsigned int>(g_state.mq_mv),
            static_cast<unsigned int>(g_state.mq_ao_mv),
            g_state.cmd_force_fan ? 1 : 0,
            g_state.cmd_mute_buzzer ? 1 : 0,
            g_state.tv3_online ? "ONLINE" : "WAIT",
            g_state.fan_is_on ? 1 : 0,
            g_state.buzzer_is_on ? 1 : 0,
            static_cast<unsigned long>(g_state.tx_ok_count),
            static_cast<unsigned long>(g_state.tx_fail_count)
        );
    } else {
        Serial.printf(
            "[TV1%s] Pkt#%lu | Temp: (ERR ID=0x%02X/%lubps) | Gas: %u ppm (GPIO4:%u mV, AO:%u mV) | Cmd[Fan:%d, Mute:%d] | TV3[%s, Fan:%d, Buz:%d] | TX(ok:%lu/err:%lu)\n",
            g_state.mock_mode ? "-MOCK" : "",
            static_cast<unsigned long>(g_state.packet_id),
            g_state.modbus_slave_id,
            static_cast<unsigned long>(g_state.modbus_baud),
            static_cast<unsigned int>(g_state.gas_ppm),
            static_cast<unsigned int>(g_state.mq_mv),
            static_cast<unsigned int>(g_state.mq_ao_mv),
            g_state.cmd_force_fan ? 1 : 0,
            g_state.cmd_mute_buzzer ? 1 : 0,
            g_state.tv3_online ? "ONLINE" : "WAIT",
            g_state.fan_is_on ? 1 : 0,
            g_state.buzzer_is_on ? 1 : 0,
            static_cast<unsigned long>(g_state.tx_ok_count),
            static_cast<unsigned long>(g_state.tx_fail_count)
        );
    }
}

uint32_t g_lastLedUpdateMs = 0;
bool g_ledBlink = false;

// Ghi màu LED RGB tích hợp tương thích cả Arduino-ESP32 v2.x (neopixelWrite) và v3.x/v4.x (rgbLedWrite)
void writeStatusRgb(uint8_t r, uint8_t g, uint8_t b) {
#if defined(ESP_ARDUINO_VERSION) && (ESP_ARDUINO_VERSION >= ESP_ARDUINO_VERSION_VAL(3, 0, 0))
    rgbLedWrite(LED_BUILTIN_PIN, r, g, b);
#else
    neopixelWrite(LED_BUILTIN_PIN, r, g, b);
#endif
}

// Hiển thị trạng thái trực quan qua LED RGB WS2812 tích hợp trên ESP32-S3 (GPIO48)
void updateOnboardRgbLed(uint32_t nowMs) {
    if (nowMs - g_lastLedUpdateMs < 500) {
        return;
    }
    g_lastLedUpdateMs = nowMs;
    g_ledBlink = !g_ledBlink;

    const bool isDanger = (g_state.gas_ppm >= GAS_DANGER_PPM) ||
                          (g_state.temp_valid && g_state.temperature >= TEMP_DANGER_C);
    const bool isWarning = (g_state.gas_ppm >= GAS_WARNING_PPM) ||
                           (g_state.temp_valid && g_state.temperature >= TEMP_WARNING_C);

    if (isDanger) {
        // Đỏ chớp tắt nhanh khi có nguy cơ rò rỉ gas / nhiệt độ nguy hiểm
        writeStatusRgb(g_ledBlink ? 64 : 0, 0, 0);
    } else if (isWarning || g_state.mock_mode) {
        // Vàng cam dịu khi cảnh báo sớm hoặc đang ở chế độ Mock
        writeStatusRgb(24, 14, 0);
    } else if (g_state.temp_valid) {
        // Xanh lá dịu khi cả hệ thống và cảm biến RS485 hoạt động ổn định
        writeStatusRgb(0, 24, 0);
    } else {
        // Xanh dương dịu khi đang chờ phản hồi từ cảm biến RS485 PTA9B01
        writeStatusRgb(0, 6, 28);
    }
}

// Tập lệnh điều khiển/kiểm thử nhanh qua Serial Monitor (115200 baud)
void handleSerialCommands() {
    if (!Serial.available()) {
        return;
    }

    String cmd = Serial.readStringUntil('\n');
    cmd.trim();
    cmd.toLowerCase();
    if (cmd.length() == 0) {
        return;
    }

    if (cmd == "mock") {
        g_state.mock_mode = !g_state.mock_mode;
        if (!g_state.mock_mode) {
            g_state.mock_alarm_test = false;
            g_state.temp_valid = false;
        }
        Serial.printf("[CMD] Che do MOCK_MODE = %s\n", g_state.mock_mode ? "ON" : "OFF");
    } else if (cmd == "alarm") {
        g_state.mock_mode = true;
        g_state.mock_alarm_test = !g_state.mock_alarm_test;
        Serial.printf("[CMD] Gia lap ro ri Gas cao = %s\n", g_state.mock_alarm_test ? "ON" : "OFF");
    } else if (cmd == "fan") {
        g_state.cmd_force_fan = !g_state.cmd_force_fan;
        espnowSendNow(g_state);
        Serial.printf("[CMD] Ep bat quat hut = %s\n", g_state.cmd_force_fan ? "ON" : "OFF");
    } else if (cmd == "mute") {
        g_state.cmd_mute_buzzer = !g_state.cmd_mute_buzzer;
        espnowSendNow(g_state);
        Serial.printf("[CMD] Ngat coi bao nham = %s\n", g_state.cmd_mute_buzzer ? "ON" : "OFF");
    } else if (cmd == "reset") {
        g_state.cmd_force_fan = false;
        g_state.cmd_mute_buzzer = false;
        espnowSendNow(g_state);
        Serial.println(F("[CMD] Da reset lenh ve che do Tu dong."));
    } else if (cmd == "mac") {
        Serial.printf("[INFO] TV1 STA MAC: %s | SoftAP IP: %s\n",
                      WiFi.macAddress().c_str(),
                      WiFi.softAPIP().toString().c_str());
    } else if (cmd == "scan") {
        sensorAutoDetectModbus(g_state);
    } else if (cmd == "status") {
        printSerialStatus();
    } else {
        Serial.println(F("[HELP] Cac lenh Serial: status | scan | mac | mock | alarm | fan | mute | reset"));
    }
}

} // namespace

void setup() {
    Serial.begin(115200);
    const uint32_t waitUsbMs = millis();
    while (!Serial && (millis() - waitUsbMs < 2000)) {
        delay(10);
    }
    delay(400);

    writeStatusRgb(0, 6, 28);

    Serial.println();
    Serial.println(F("============================================================"));
    Serial.println(F("  HE THONG GIAM SAT RO RI KHI GAS & BAO CHAY PHONG TRO"));
    Serial.println(F("  Node TV1: Kitchen Sensor Node & On-device Web Server"));
    Serial.printf("  Phan cung: %s | RS485(TX=%d, RX=%d) | MQ=GPIO%d\n",
                  BOARD_NAME_STR, RS485_TX_PIN, RS485_RX_PIN, MQ_ADC_PIN);
    Serial.println(F("  Cong nghe: T02 (PTA9B01 RS485) | T06 (ESP-NOW) | T07 (Web)"));
    Serial.println(F("============================================================"));

    g_state.mock_mode = (MOCK_MODE != 0);
    g_state.temperature = 0.0f;
    g_state.temp_valid = false;
    g_state.gas_ppm = 0;

    // Bước 1: Khởi tạo phần cứng đọc cảm biến (Modbus RS485 + ADC1 MQ)
    sensorInit(g_state);

    // Bước 2: Khởi tạo Wi-Fi SoftAP (chế độ AP_STA, cố định Channel 1) & HTTP Web Server
    // Lưu ý: Phải mở Wi-Fi trước khi gọi espnowInit() để đồng bộ kênh RF
    webServerInit(g_state);

    // Bước 3: Khởi tạo giao tiếp không dây ESP-NOW hai chiều với YoloUNO (TV3)
    espnowInit(g_state);

    Serial.println(F("[SYSTEM] Khoi dong hoan tat! Go 'help' tren Serial de xem lenh test."));
}

void loop() {
    const uint32_t nowMs = millis();

    // Toàn bộ tác vụ đều chạy non-blocking bằng millis(), đảm bảo Web Server phản hồi tức thời
    sensorUpdate(g_state, nowMs);
    espnowUpdate(g_state, nowMs);
    webServerUpdate();
    handleSerialCommands();
    updateOnboardRgbLed(nowMs);

    if (nowMs - g_lastSerialLogMs >= SERIAL_LOG_INTERVAL_MS) {
        g_lastSerialLogMs = nowMs;
        printSerialStatus();
    }
}
