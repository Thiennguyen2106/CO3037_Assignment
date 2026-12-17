#include "espnow_comm.h"
#include "config.h"

#include <WiFi.h>
#include <esp_idf_version.h>
#include <esp_now.h>
#include <esp_wifi.h>
#include <string.h>

namespace {

// Spinlock bảo vệ dữ liệu dùng chung giữa callback Wi-Fi (Core 0) và vòng lặp chính (Core 1)
portMUX_TYPE s_espnowMux = portMUX_INITIALIZER_UNLOCKED;

bool s_hasNewAck = false;
AckStatusPacket s_latestAck = {false, false};
uint8_t s_senderMac[6] = {0};

uint32_t s_isrTxOk = 0;
uint32_t s_isrTxFail = 0;
bool s_isrLastTxOk = false;

uint32_t s_lastSendMs = 0;
bool s_espnowReady = false;

// Callback xác nhận truyền ở tầng MAC (chạy trong ngữ cảnh Wi-Fi task trên Core 0)
// Tương thích cả ESP-IDF < 5.5 (Arduino-ESP32 v2.x / v3.0-3.2) và ESP-IDF >= 5.5 (Arduino-ESP32 v3.3+ / v4.x)
#if (defined(ESP_IDF_VERSION) && (ESP_IDF_VERSION >= ESP_IDF_VERSION_VAL(5, 5, 0))) || \
    (defined(ESP_ARDUINO_VERSION) && (ESP_ARDUINO_VERSION >= ESP_ARDUINO_VERSION_VAL(3, 3, 0)))
void onDataSent(const wifi_tx_info_t *tx_info, esp_now_send_status_t status) {
    (void)tx_info;
#else
void onDataSent(const uint8_t *mac_addr, esp_now_send_status_t status) {
    (void)mac_addr;
#endif
    portENTER_CRITICAL(&s_espnowMux);
    const bool ok = (status == ESP_NOW_SEND_SUCCESS);
    s_isrLastTxOk = ok;
    if (ok) {
        ++s_isrTxOk;
    } else {
        ++s_isrTxFail;
    }
    portEXIT_CRITICAL(&s_espnowMux);
}

// Callback nhận gói AckStatusPacket phản hồi từ YoloUNO (TV3)
// Tương thích cả Arduino-ESP32 v2.x lẫn v3.x / v4.x
#if (defined(ESP_IDF_VERSION) && (ESP_IDF_VERSION >= ESP_IDF_VERSION_VAL(5, 0, 0))) || \
    (defined(ESP_ARDUINO_VERSION) && (ESP_ARDUINO_VERSION >= ESP_ARDUINO_VERSION_VAL(3, 0, 0)))
void onDataRecv(const esp_now_recv_info_t *recv_info, const uint8_t *incomingData, int len) {
    const uint8_t *mac_addr = recv_info ? recv_info->src_addr : nullptr;
#else
void onDataRecv(const uint8_t *mac_addr, const uint8_t *incomingData, int len) {
#endif
    if (incomingData == nullptr || len != static_cast<int>(sizeof(AckStatusPacket))) {
        return;
    }

    AckStatusPacket pkt;
    memcpy(&pkt, incomingData, sizeof(AckStatusPacket));

    portENTER_CRITICAL(&s_espnowMux);
    s_latestAck = pkt;
    s_hasNewAck = true;
    if (mac_addr != nullptr) {
        memcpy(s_senderMac, mac_addr, 6);
    }
    portEXIT_CRITICAL(&s_espnowMux);
}

} // namespace

bool espnowInit(SystemState &state) {
    (void)state;

    // Đảm bảo radio đang ở đúng kênh cố định trước khi khởi tạo ESP-NOW
    esp_wifi_set_channel(WIFI_CHANNEL, WIFI_SECOND_CHAN_NONE);

    if (esp_now_init() != ESP_OK) {
        Serial.println(F("[ESP-NOW] Loi khoi tao esp_now_init()!"));
        s_espnowReady = false;
        return false;
    }

    esp_now_register_send_cb(onDataSent);
    esp_now_register_recv_cb(onDataRecv);

    esp_now_peer_info_t peerInfo;
    memset(&peerInfo, 0, sizeof(peerInfo));
    memcpy(peerInfo.peer_addr, YOLO_UNO_MAC, 6);
    peerInfo.channel = WIFI_CHANNEL; // Giữ cùng kênh với SoftAP (Channel 1)
    peerInfo.ifidx = WIFI_IF_STA;    // Giao tiếp ESP-NOW qua interface STA của chế độ AP_STA
    peerInfo.encrypt = false;

    if (!esp_now_is_peer_exist(YOLO_UNO_MAC)) {
        if (esp_now_add_peer(&peerInfo) != ESP_OK) {
            Serial.println(F("[ESP-NOW] Loi dang ky Peer YoloUNO (TV3)!"));
            s_espnowReady = false;
            return false;
        }
    }

    s_espnowReady = true;
    Serial.printf("[ESP-NOW] San sang tren Channel %d | Peer TV3: %02X:%02X:%02X:%02X:%02X:%02X\n",
                  WIFI_CHANNEL,
                  YOLO_UNO_MAC[0], YOLO_UNO_MAC[1], YOLO_UNO_MAC[2],
                  YOLO_UNO_MAC[3], YOLO_UNO_MAC[4], YOLO_UNO_MAC[5]);
    return true;
}

bool espnowSendNow(SystemState &state) {
    if (!s_espnowReady) {
        return false;
    }

    SensorPacket txData;
    txData.packet_id = state.packet_id++;
    txData.temperature = state.temp_valid ? state.temperature : -99.9f;
    txData.gas_ppm = state.gas_ppm;
    txData.cmd_force_fan = state.cmd_force_fan;
    txData.cmd_mute_buzzer = state.cmd_mute_buzzer;

    const esp_err_t result = esp_now_send(
        YOLO_UNO_MAC,
        reinterpret_cast<const uint8_t *>(&txData),
        sizeof(txData)
    );

    s_lastSendMs = millis();
    return (result == ESP_OK);
}

void espnowUpdate(SystemState &state, uint32_t nowMs) {
    // 1. Đồng bộ kết quả truyền và gói phản hồi AckStatusPacket từ vùng nhớ ngắt an toàn
    bool gotAck = false;
    AckStatusPacket ackCopy = {false, false};
    uint8_t macCopy[6] = {0};

    portENTER_CRITICAL(&s_espnowMux);
    state.tx_ok_count = s_isrTxOk;
    state.tx_fail_count = s_isrTxFail;
    state.last_tx_ok = s_isrLastTxOk;
    if (s_hasNewAck) {
        gotAck = true;
        ackCopy = s_latestAck;
        memcpy(macCopy, s_senderMac, 6);
        s_hasNewAck = false;
    }
    portEXIT_CRITICAL(&s_espnowMux);

    if (gotAck) {
        state.fan_is_on = ackCopy.fan_is_on;
        state.buzzer_is_on = ackCopy.buzzer_is_on;
        state.ack_rx_count++;
        state.last_ack_ms = nowMs;
        state.tv3_online = true;
        memcpy(state.last_tv3_mac, macCopy, 6);
    } else if (state.tv3_online && (nowMs - state.last_ack_ms > TV3_ACK_TIMEOUT_MS)) {
        state.tv3_online = false;
    }

    // Trong chế độ MOCK_MODE (khi chưa bật mạch TV3), mô phỏng phản hồi chấp hành để dễ kiểm thử nút bấm Web
    if (state.mock_mode && !state.tv3_online) {
        const bool dangerGas = (state.gas_ppm >= GAS_DANGER_PPM);
        state.fan_is_on = state.cmd_force_fan || dangerGas;
        state.buzzer_is_on = dangerGas && (!state.cmd_mute_buzzer);
    }

    // 2. Truyền gói dữ liệu định kỳ 1 giây/lần theo đúng đặc tả T06
    if (nowMs - s_lastSendMs >= ESPNOW_SEND_INTERVAL_MS) {
        espnowSendNow(state);
    }
}
