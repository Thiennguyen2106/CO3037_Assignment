#include "web_server.h"
#include "config.h"
#include "espnow_comm.h"
#include "web_ui.h"

#include <WiFi.h>
#include <WebServer.h>
#include <ESPmDNS.h>
#include <esp_wifi.h>

namespace {

WebServer s_server(WEB_SERVER_PORT);
SystemState *s_state = nullptr;

// Đóng gói JSON bằng bộ đệm tĩnh trên stack (tránh phân mảnh bộ nhớ Heap khi chạy liên tục 24/7)
void sendJsonStatus() {
    if (s_state == nullptr) {
        s_server.send(500, "application/json", "{\"error\":\"uninitialized\"}");
        return;
    }

    char json[640];
    const uint32_t uptimeSec = millis() / 1000UL;
    const int apClients = WiFi.softAPgetStationNum();

    snprintf(
        json,
        sizeof(json),
        "{"
        "\"packet_id\":%lu,"
        "\"temp\":%.1f,"
        "\"pt100_ohm\":%.1f,"
        "\"temp_valid\":%s,"
        "\"gas_ppm\":%u,"
        "\"mq_mv\":%u,"
        "\"mq_ao_mv\":%u,"
        "\"mb_id\":%u,"
        "\"mb_baud\":%lu,"
        "\"mb_ok\":%lu,"
        "\"mb_err\":%lu,"
        "\"cmd_force_fan\":%s,"
        "\"cmd_mute_buzzer\":%s,"
        "\"fan_is_on\":%s,"
        "\"buzzer_is_on\":%s,"
        "\"last_tx_ok\":%s,"
        "\"tv3_online\":%s,"
        "\"tx_ok\":%lu,"
        "\"tx_fail\":%lu,"
        "\"ack_cnt\":%lu,"
        "\"mock_mode\":%s,"
        "\"mock_alarm\":%s,"
        "\"clients\":%d,"
        "\"uptime_s\":%lu"
        "}",
        static_cast<unsigned long>(s_state->packet_id),
        s_state->temperature,
        s_state->pt100_ohm,
        s_state->temp_valid ? "true" : "false",
        static_cast<unsigned int>(s_state->gas_ppm),
        static_cast<unsigned int>(s_state->mq_mv),
        static_cast<unsigned int>(s_state->mq_ao_mv),
        static_cast<unsigned int>(s_state->modbus_slave_id),
        static_cast<unsigned long>(s_state->modbus_baud),
        static_cast<unsigned long>(s_state->modbus_ok_count),
        static_cast<unsigned long>(s_state->modbus_err_count),
        s_state->cmd_force_fan ? "true" : "false",
        s_state->cmd_mute_buzzer ? "true" : "false",
        s_state->fan_is_on ? "true" : "false",
        s_state->buzzer_is_on ? "true" : "false",
        s_state->last_tx_ok ? "true" : "false",
        s_state->tv3_online ? "true" : "false",
        static_cast<unsigned long>(s_state->tx_ok_count),
        static_cast<unsigned long>(s_state->tx_fail_count),
        static_cast<unsigned long>(s_state->ack_rx_count),
        s_state->mock_mode ? "true" : "false",
        s_state->mock_alarm_test ? "true" : "false",
        apClients,
        static_cast<unsigned long>(uptimeSec)
    );

    s_server.sendHeader("Cache-Control", "no-store, no-cache, must-revalidate");
    s_server.sendHeader("Access-Control-Allow-Origin", "*");
    s_server.send(200, "application/json; charset=utf-8", json);
}

void handleRoot() {
    s_server.send_P(200, "text/html; charset=utf-8", INDEX_HTML);
}

void handleControl() {
    if (s_state == nullptr) {
        s_server.send(500, "application/json", "{\"error\":\"uninitialized\"}");
        return;
    }

    bool needImmediateEspNow = false;

    if (s_server.hasArg("action")) {
        const String action = s_server.arg("action");
        if (action == "toggle_fan") {
            s_state->cmd_force_fan = !s_state->cmd_force_fan;
            needImmediateEspNow = true;
        } else if (action == "toggle_mute") {
            s_state->cmd_mute_buzzer = !s_state->cmd_mute_buzzer;
            needImmediateEspNow = true;
        } else if (action == "reset") {
            s_state->cmd_force_fan = false;
            s_state->cmd_mute_buzzer = false;
            needImmediateEspNow = true;
        } else if (action == "toggle_mock") {
            s_state->mock_mode = !s_state->mock_mode;
            if (!s_state->mock_mode) {
                s_state->mock_alarm_test = false;
                s_state->temp_valid = false;
            }
            needImmediateEspNow = true;
        } else if (action == "toggle_mock_alarm") {
            s_state->mock_alarm_test = !s_state->mock_alarm_test;
            needImmediateEspNow = true;
        }
    }

    // Hỗ trợ đặt trực tiếp từng tham số qua query string (VD: /api/control?force_fan=1&mute_buzzer=0)
    if (s_server.hasArg("force_fan")) {
        const String v = s_server.arg("force_fan");
        s_state->cmd_force_fan = (v == "1" || v == "true");
        needImmediateEspNow = true;
    }
    if (s_server.hasArg("mute_buzzer")) {
        const String v = s_server.arg("mute_buzzer");
        s_state->cmd_mute_buzzer = (v == "1" || v == "true");
        needImmediateEspNow = true;
    }

    // Đẩy lệnh khẩn cấp sang YoloUNO (TV3) ngay lập tức (< 10ms) không cần đợi chu kỳ 1 giây
    if (needImmediateEspNow) {
        espnowSendNow(*s_state);
        if (s_state->mock_mode && !s_state->tv3_online) {
            const bool dangerGas = (s_state->gas_ppm >= GAS_DANGER_PPM);
            s_state->fan_is_on = s_state->cmd_force_fan || dangerGas;
            s_state->buzzer_is_on = dangerGas && (!s_state->cmd_mute_buzzer);
        }
    }

    sendJsonStatus();
}

void handleHealth() {
    s_server.send(200, "application/json", "{\"ok\":true,\"node\":\"TV1_Kitchen_Sensor_Node\"}");
}

void handleNotFound() {
    // Điều hướng các đường dẫn lạ về trang chủ để thao tác trên điện thoại thuận tiện hơn
    s_server.sendHeader("Location", "/", true);
    s_server.send(302, "text/plain", "");
}

} // namespace

bool webServerInit(SystemState &state) {
    s_state = &state;

    // Bắt buộc dùng WIFI_AP_STA để vừa phát Web Server (SoftAP) vừa truyền/nhận ESP-NOW (STA)
    WiFi.persistent(false);
    WiFi.mode(WIFI_AP_STA);

    // Tắt chế độ ngủ tiết kiệm điện của Wi-Fi để giữ phản hồi HTTP mượt và độ trễ ESP-NOW < 10ms
    WiFi.setSleep(false);
    esp_wifi_set_ps(WIFI_PS_NONE);

    const IPAddress localIp(192, 168, 4, 1);
    const IPAddress gateway(192, 168, 4, 1);
    const IPAddress subnet(255, 255, 255, 0);
    WiFi.softAPConfig(localIp, gateway, subnet);

    const bool apOk = (strlen(WIFI_AP_PASS) >= 8)
        ? WiFi.softAP(WIFI_AP_SSID, WIFI_AP_PASS, WIFI_CHANNEL, 0, WIFI_MAX_CLIENTS)
        : WiFi.softAP(WIFI_AP_SSID, nullptr, WIFI_CHANNEL, 0, WIFI_MAX_CLIENTS);

    if (!apOk) {
        Serial.println(F("[WEB] Loi khoi tao Wi-Fi SoftAP!"));
        return false;
    }

    // Cố định kênh radio lần nữa sau khi mở SoftAP
    esp_wifi_set_channel(WIFI_CHANNEL, WIFI_SECOND_CHAN_NONE);

    if (MDNS.begin(MDNS_HOSTNAME)) {
        MDNS.addService("http", "tcp", WEB_SERVER_PORT);
    }

    // Đăng ký các endpoint HTTP
    s_server.on("/", HTTP_GET, handleRoot);
    s_server.on("/api/status", HTTP_GET, sendJsonStatus);
    s_server.on("/api/control", HTTP_POST, handleControl);
    s_server.on("/api/control", HTTP_GET, handleControl);
    s_server.on("/health", HTTP_GET, handleHealth);
    s_server.onNotFound(handleNotFound);

    s_server.begin();

    Serial.println(F("============================================================"));
    Serial.printf("[WIFI] SoftAP SSID : %s (Channel %d)\n", WIFI_AP_SSID, WIFI_CHANNEL);
    Serial.printf("[WIFI] IP Web UI   : http://%s/  (hoac http://%s.local/)\n",
                  WiFi.softAPIP().toString().c_str(), MDNS_HOSTNAME);
    Serial.printf("[WIFI] STA MAC TV1 : %s  <-- Cung cap MAC nay cho TV3!\n",
                  WiFi.macAddress().c_str());
    Serial.println(F("============================================================"));
    return true;
}

void webServerUpdate() {
    s_server.handleClient();
}
