/**
 * ============================================================================
 * Master Node Firmware - Thanh vien 3 (T03 BLE, T04 TinyML, ESP-NOW, Serial JSON)
 * Project: Smart Dorm Kitchen Safety & Gas Leak Monitor
 * Targets:
 *   - env:esp32s3_n16r8 : ESP32-S3-WROOM-1 N16R8 (44-pin, 16MB Flash, 8MB PSRAM)
 *   - env:yolo_uno      : OhStem YoloUNO (ESP32-S3)
 * Hardware (100% MOSFET & Active Buzzer):
 *   - GPIO 4  : MKE-M06 MOSFET SIG (Active-HIGH: HIGH=ON, LOW=OFF -> SUNON 5V Fan)
 *   - GPIO 5  : MKE-M03 Active Buzzer SIG (Active-HIGH digitalWrite ONLY, NO tone())
 *   - GPIO 15 : INMP441 I2S WS / LRCLK (L/R tied to GND -> LEFT channel)
 *   - GPIO 16 : INMP441 I2S SCK / BCLK
 *   - GPIO 17 : INMP441 I2S SD / DOUT
 * ============================================================================
 */

#include <Arduino.h>
#include <WiFi.h>
#include <esp_wifi.h>
#include <esp_now.h>
#include <esp_timer.h>
#include <driver/i2s_std.h>
#include <BLEDevice.h>
#include <BLEUtils.h>
#include <BLEScan.h>
#include <BLEAdvertisedDevice.h>
#include <ctype.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "protocol.h"
#include "yolo_uno_audio_model.h"
#include "safety_controller.h"

// ---------------------- Pin Mapping (Per Target Board) ----------------------
#ifdef HW_BOARD_YOLO_UNO
// OhStem Yolo:UNO (ESP32-S3, Arduino UNO form factor - official pins_arduino.h):
//   Note: GPIO 15 & GPIO 16 are not exposed on Yolo:UNO headers; use D5..D9 in a row:
//   D5=GPIO8, D6=GPIO9, D7=GPIO10 (PIN_I2S_SCK), D8=GPIO17 (PIN_I2S_FS), D9=GPIO18 (PIN_I2S_SD)
#define PIN_MOSFET_FAN          GPIO_NUM_8    // Yolo:UNO D5 -> MKE-M06 MOSFET SIG (Active-HIGH)
#define PIN_BUZZER              GPIO_NUM_9    // Yolo:UNO D6 -> MKE-M03 Active Buzzer SIG (Active-HIGH)
#define PIN_I2S_SCK             GPIO_NUM_10   // Yolo:UNO D7 -> INMP441 SCK / BCLK
#define PIN_I2S_WS              GPIO_NUM_17   // Yolo:UNO D8 -> INMP441 WS / LRCLK
#define PIN_I2S_SD              GPIO_NUM_18   // Yolo:UNO D9 -> INMP441 SD / DOUT
#define PIN_BLE_LED             GPIO_NUM_48   // LED đơn D13 tích hợp trên Yolo:UNO
#define PIN_MAP_SUMMARY         "MOSFET_FAN=D5(GPIO8), BUZZER=D6(GPIO9), I2S_SCK=D7(GPIO10), I2S_WS=D8(GPIO17), I2S_SD=D9(GPIO18)"
#else
// ESP32-S3-WROOM-1 N16R8 (44-pin left header J1)
#define PIN_MOSFET_FAN          GPIO_NUM_4    // MKE-M06 MOSFET SIG (Active-HIGH)
#define PIN_BUZZER              GPIO_NUM_5    // MKE-M03 Active Buzzer SIG (Active-HIGH)
#define PIN_I2S_WS              GPIO_NUM_15   // INMP441 WS / LRCLK
#define PIN_I2S_SCK             GPIO_NUM_16   // INMP441 SCK / BCLK
#define PIN_I2S_SD              GPIO_NUM_17   // INMP441 SD / DOUT
#define PIN_MAP_SUMMARY         "MOSFET_FAN=GPIO4 (Active-HIGH), BUZZER=GPIO5 (Active-HIGH), I2S_WS=GPIO15, I2S_SCK=GPIO16, I2S_SD=GPIO17"
#endif

// ---------------------- System & Protocol Parameters ------------------------
// Synchronized with TV1 standard (protocol.h & config.h):
//   - WIFI_CHANNEL         = 1
//   - TV3_ACK_TIMEOUT_MS   = 3500 ms
//   - RS485 invalid temp   = -99.9f sentinel
#define TV3_ESPNOW_CHANNEL      1
#define TV1_OFFLINE_TIMEOUT_MS  3500UL
#define TV1_TEMP_INVALID_MIN_C  -50.0f
#define TV1_TEMP_FALLBACK_C     29.5f
#define TV3_SERIAL_BAUD         115200UL
#define TV3_SERIAL_REPORT_MS    1000UL

#define DEFAULT_BLE_RSSI_THRESH -68
#define BLE_PRESENCE_TTL_MS     8000
#define I2S_READ_CHUNK_SAMPLES  512
#define I2S_STARTUP_SKIP_CHUNKS 10            // 320 ms > 256 ms INMP441 2^18-SCK power-up mute @ 16 kHz
#define INMP441_DIGITAL_GAIN    6.0f          // +15.6 dB digital gain: keeps 65-70 dB SPL leaks @ 1m clear, 100 dB SPL unclipped

#ifdef HW_BOARD_N16R8
#define BOARD_DISPLAY_NAME      "ESP32-S3-WROOM-1 N16R8"
#else
#define BOARD_DISPLAY_NAME      "YoloUNO ESP32-S3"
#endif

// Protocol 1 binary structs (SensorPacket=12B, AckStatusPacket=2B) are imported
// directly from TV1's official "protocol.h".

// ---------------------- Shared State (FreeRTOS Safe) ------------------------
static portMUX_TYPE g_state_mux = portMUX_INITIALIZER_UNLOCKED;

static float    g_temp_c           = TV1_TEMP_FALLBACK_C;
static bool     g_temp_valid       = true;
static uint16_t g_gas_ppm          = 120;
static bool     g_tv1_force_fan    = false;
static bool     g_tv1_mute_buz     = false;
static bool     g_tv2_force_fan       = false;
static bool     g_tv2_override_fan    = false;
static bool     g_tv2_mute_buz        = false;
static bool     g_tv2_force_buzzer    = false;
static bool     g_tv2_override_buzzer = false;

static bool     g_ble_present      = false;
static bool     g_ble_override     = false;
static bool     g_ble_override_val = false;
static uint32_t g_last_ble_ms      = 0;
static int      g_last_ble_rssi    = -127;
static int      g_ble_rssi_thresh  = DEFAULT_BLE_RSSI_THRESH;
static char     g_ble_mac_prefix[20]  = "";
static char     g_ble_name_substr[32] = "";

static char     g_audio_event[24]  = "normal";
static float    g_audio_conf       = 1.0f;
static float    g_audio_rms        = 0.0f;
static float    g_audio_gas_prob   = 0.0f;
static float    g_audio_smoke_prob = 0.0f;
static float    g_audio_streak_s   = 0.0f;
static float    g_noise_floor_rms  = 80.0f;
static float    g_gas_delta_ppm    = 0.0f;
static float    g_temp_delta_c     = 0.0f;
static float    g_gas_delta_15s    = 0.0f;
static float    g_gas_mono         = 0.0f;
static float    g_gas_baseline     = 120.0f;
static bool     g_mq_valid         = true;
static volatile bool g_reset_history_req = false;
static volatile bool g_buzzer_phys_high  = false;
static volatile bool g_emit_json_now     = false;

static bool     g_debug_enabled        = false;
static uint32_t g_last_pkt_id          = 0;
static uint32_t g_espnow_rx_count      = 0;
static uint32_t g_espnow_lost_count    = 0;
static uint32_t g_espnow_dup_count     = 0;
static uint32_t g_espnow_bad_len_cnt   = 0;
static uint32_t g_espnow_ack_ok_cnt    = 0;
static uint32_t g_espnow_ack_fail_cnt  = 0;
static uint32_t g_last_espnow_rx_ms    = 0;
static bool     g_espnow_has_rx        = false;
static uint8_t  g_last_tv1_mac[6]      = {0};
static bool     g_tv1_mac_known        = false;
static bool     g_need_espnow_ack      = false;

static float    g_infer_last_ms    = 0.0f;
static float    g_infer_min_ms     = 99999.0f;
static float    g_infer_max_ms     = 0.0f;
static double   g_infer_sum_ms     = 0.0;
static uint32_t g_infer_count      = 0;

static SafetyActuatorOutputs g_outputs = {false, false, false, false};

static int16_t           g_audio_clip[YOLO_AUDIO_CLIP_SAMPLES];
static int32_t           g_i2s_raw_chunk[I2S_READ_CHUNK_SAMPLES];
static i2s_chan_handle_t g_i2s_rx_chan = nullptr;
static BLEScan*          g_ble_scan    = nullptr;
static YoloAudioSmoother g_smoother;

// ---------------------- String & JSON Parsing Helpers -----------------------
static bool containsIgnoreCase(const char* haystack, const char* needle) {
    if (!needle || needle[0] == '\0') return true;
    if (!haystack) return false;
    size_t nlen = strlen(needle);
    for (const char* h = haystack; *h != '\0'; ++h) {
        size_t i = 0;
        while (i < nlen && h[i] != '\0' &&
               tolower((unsigned char)h[i]) == tolower((unsigned char)needle[i])) {
            ++i;
        }
        if (i == nlen) return true;
    }
    return false;
}

static bool isTv1OnlineLocked(uint32_t now_ms) {
    return g_espnow_has_rx && ((now_ms - g_last_espnow_rx_ms) <= TV1_OFFLINE_TIMEOUT_MS);
}

static bool isValidTv1Temp(float temp_c) {
    // TV1 sends -99.9f when RS485 PTA9B01 sensor loses signal
    return isfinite(temp_c) && (temp_c > TV1_TEMP_INVALID_MIN_C) && (temp_c <= 200.0f);
}

static const char* findJsonKeyValue(const char* json, const char* key) {
    char pattern[40];
    snprintf(pattern, sizeof(pattern), "\"%s\"", key);
    const char* p = strstr(json, pattern);
    if (!p) return nullptr;
    p += strlen(pattern);
    while (*p == ' ' || *p == '\t') ++p;
    if (*p != ':') return nullptr;
    ++p;
    while (*p == ' ' || *p == '\t') ++p;
    return p;
}

static bool parseJsonStringField(const char* json, const char* key, char* out_buf, size_t out_size) {
    if (!out_buf || out_size == 0) return false;
    const char* p = findJsonKeyValue(json, key);
    if (!p || *p != '"') return false;
    ++p;
    size_t n = 0;
    while (*p != '\0' && *p != '"') {
        if (*p == '\\' && p[1] != '\0') ++p;
        if (n + 1 < out_size) {
            out_buf[n++] = *p;
        }
        ++p;
    }
    if (*p != '"') return false;
    out_buf[n] = '\0';
    return true;
}

static bool parseBoolToken(const char* p, bool* out_val) {
    if (!p || !out_val) return false;
    bool quoted = (*p == '"');
    if (quoted) ++p;

    auto is_delim = [&](char c) {
        return quoted ? (c == '"') : (!isalnum((unsigned char)c) && c != '_');
    };

    if (strncasecmp(p, "true", 4) == 0 && is_delim(p[4])) {
        *out_val = true;
        return true;
    }
    if (strncasecmp(p, "false", 5) == 0 && is_delim(p[5])) {
        *out_val = false;
        return true;
    }
    if (strncasecmp(p, "on", 2) == 0 && is_delim(p[2])) {
        *out_val = true;
        return true;
    }
    if (strncasecmp(p, "off", 3) == 0 && is_delim(p[3])) {
        *out_val = false;
        return true;
    }
    if (p[0] == '1' && is_delim(p[1])) {
        *out_val = true;
        return true;
    }
    if (p[0] == '0' && is_delim(p[1])) {
        *out_val = false;
        return true;
    }
    return false;
}

static bool parseJsonBoolField(const char* json, const char* key, bool* out_val) {
    const char* p = findJsonKeyValue(json, key);
    if (!p) return false;
    return parseBoolToken(p, out_val);
}

static bool parseJsonAutoField(const char* json, const char* key) {
    const char* p = findJsonKeyValue(json, key);
    if (!p || *p != '"') return false;
    ++p;
    return (strncasecmp(p, "auto", 4) == 0 && p[4] == '"');
}

static bool parseJsonAnyBool(const char* json, const char* const* keys, size_t num_keys, bool* out_val) {
    for (size_t i = 0; i < num_keys; ++i) {
        if (parseJsonBoolField(json, keys[i], out_val)) return true;
    }
    return false;
}

static bool parseJsonAnyAuto(const char* json, const char* const* keys, size_t num_keys) {
    for (size_t i = 0; i < num_keys; ++i) {
        if (parseJsonAutoField(json, keys[i])) return true;
    }
    return false;
}

// ---------------------- Protocol 1: TV1 <-> TV3 (ESP-NOW) -------------------
#if defined(ESP_IDF_VERSION) && defined(ESP_IDF_VERSION_VAL) && (ESP_IDF_VERSION >= ESP_IDF_VERSION_VAL(5, 5, 0))
void onEspNowSent(const esp_now_send_info_t* tx_info, esp_now_send_status_t status) {
    (void)tx_info;
#else
void onEspNowSent(const uint8_t* mac_addr, esp_now_send_status_t status) {
    (void)mac_addr;
#endif
    portENTER_CRITICAL_ISR(&g_state_mux);
    if (status == ESP_NOW_SEND_SUCCESS) {
        g_espnow_ack_ok_cnt++;
    } else {
        g_espnow_ack_fail_cnt++;
    }
    portEXIT_CRITICAL_ISR(&g_state_mux);
}

#if defined(ESP_IDF_VERSION_MAJOR) && (ESP_IDF_VERSION_MAJOR >= 5)
void onEspNowRecv(const esp_now_recv_info_t* recv_info, const uint8_t* data, int len) {
    if (!recv_info || !recv_info->src_addr) return;
    const uint8_t* mac_addr = recv_info->src_addr;
#else
void onEspNowRecv(const uint8_t* mac_addr, const uint8_t* data, int len) {
    if (!mac_addr) return;
#endif
    if (!data || len != (int)sizeof(SensorPacket)) {
        portENTER_CRITICAL_ISR(&g_state_mux);
        g_espnow_bad_len_cnt++;
        portEXIT_CRITICAL_ISR(&g_state_mux);
        return;
    }

    SensorPacket pkt;
    memcpy(&pkt, data, sizeof(SensorPacket));
    uint32_t now_ms = millis();

    portENTER_CRITICAL_ISR(&g_state_mux);
    bool was_online = isTv1OnlineLocked(now_ms);
    if (isValidTv1Temp(pkt.temperature)) {
        g_temp_c     = pkt.temperature;
        g_temp_valid = true;
    } else {
        // RS485 disconnected (-99.9f sentinel from TV1): keep safe fallback for Fusion MLP
        g_temp_valid = false;
    }
    g_gas_ppm       = pkt.gas_ppm;
    g_tv1_force_fan = pkt.cmd_force_fan;
    g_tv1_mute_buz  = pkt.cmd_mute_buzzer;

    if (g_espnow_has_rx) {
        if (pkt.packet_id > g_last_pkt_id + 1U) {
            uint32_t gap = pkt.packet_id - g_last_pkt_id - 1U;
            if (gap < 10000U) {
                g_espnow_lost_count += gap;
            }
        } else if (pkt.packet_id == g_last_pkt_id) {
            g_espnow_dup_count++;
        }
    }
    g_last_pkt_id       = pkt.packet_id;
    g_espnow_rx_count++;
    g_last_espnow_rx_ms = now_ms;
    g_espnow_has_rx     = true;
    memcpy(g_last_tv1_mac, mac_addr, 6);
    g_tv1_mac_known     = true;
    g_need_espnow_ack   = true;
    if (!was_online) {
        g_emit_json_now = true;
    }
    portEXIT_CRITICAL_ISR(&g_state_mux);
}

// ---------------------- T03: BLE Presence Scanner ---------------------------
class DormBleCallback : public BLEAdvertisedDeviceCallbacks {
    void onResult(BLEAdvertisedDevice advertisedDevice) override {
        int rssi = advertisedDevice.getRSSI();
        String addr_str = advertisedDevice.getAddress().toString();
        String name_str = advertisedDevice.haveName() ? advertisedDevice.getName() : String("");

        int thresh = DEFAULT_BLE_RSSI_THRESH;
        char mac_prefix[20];
        char name_sub[32];
        bool debug = false;

        portENTER_CRITICAL(&g_state_mux);
        thresh = g_ble_rssi_thresh;
        strncpy(mac_prefix, g_ble_mac_prefix, sizeof(mac_prefix) - 1);
        mac_prefix[sizeof(mac_prefix) - 1] = '\0';
        strncpy(name_sub, g_ble_name_substr, sizeof(name_sub) - 1);
        name_sub[sizeof(name_sub) - 1] = '\0';
        debug = g_debug_enabled;
        portEXIT_CRITICAL(&g_state_mux);

        bool mac_ok = (mac_prefix[0] == '\0') ||
                      (strncasecmp(addr_str.c_str(), mac_prefix, strlen(mac_prefix)) == 0);
        bool name_ok = (name_sub[0] == '\0') ||
                       containsIgnoreCase(name_str.c_str(), name_sub);
        bool matched = (rssi >= thresh) && mac_ok && name_ok;

        if (matched) {
            portENTER_CRITICAL(&g_state_mux);
            g_last_ble_ms   = millis();
            if (!g_ble_override) {
                g_ble_present = true;
            }
            g_last_ble_rssi = rssi;
            portEXIT_CRITICAL(&g_state_mux);
        }

        if (debug && rssi >= (thresh - 10)) {
            Serial.printf("[BLE] mac=%s rssi=%d name=\"%s\" match=%s\n",
                          addr_str.c_str(), rssi, name_str.c_str(), matched ? "YES" : "no");
        }
    }
};

void taskBleScanner(void* pvParameters) {
    (void)pvParameters;
    BLEDevice::init("YoloUNO-SafetyHub");
    g_ble_scan = BLEDevice::getScan();
    g_ble_scan->setAdvertisedDeviceCallbacks(new DormBleCallback());
    g_ble_scan->setActiveScan(true);
    g_ble_scan->setInterval(160);
    g_ble_scan->setWindow(80);

    for (;;) {
        g_ble_scan->start(2, false);
        g_ble_scan->clearResults();

        uint32_t now = millis();
        portENTER_CRITICAL(&g_state_mux);
        if (g_ble_override) {
            g_ble_present = g_ble_override_val;
        } else if (g_ble_present && (now - g_last_ble_ms > BLE_PRESENCE_TTL_MS)) {
            g_ble_present = false;
        }
        portEXIT_CRITICAL(&g_state_mux);

        vTaskDelay(pdMS_TO_TICKS(1000));
    }
}

// ---------------------- T04: INMP441 I2S DMA + TinyML -----------------------
static bool initI2S_INMP441() {
    i2s_chan_config_t chan_cfg = I2S_CHANNEL_DEFAULT_CONFIG(I2S_NUM_0, I2S_ROLE_MASTER);
    chan_cfg.dma_desc_num = 8;
    chan_cfg.dma_frame_num = I2S_READ_CHUNK_SAMPLES;

    if (i2s_new_channel(&chan_cfg, nullptr, &g_i2s_rx_chan) != ESP_OK) {
        return false;
    }

    i2s_std_config_t std_cfg = {
        .clk_cfg = I2S_STD_CLK_DEFAULT_CONFIG(YOLO_AUDIO_SR),
        .slot_cfg = I2S_STD_PHILIPS_SLOT_DEFAULT_CONFIG(I2S_DATA_BIT_WIDTH_32BIT, I2S_SLOT_MODE_MONO),
        .gpio_cfg = {
            .mclk = I2S_GPIO_UNUSED,
            .bclk = PIN_I2S_SCK,
            .ws = PIN_I2S_WS,
            .dout = I2S_GPIO_UNUSED,
            .din = PIN_I2S_SD,
            .invert_flags = {
                .mclk_inv = false,
                .bclk_inv = false,
                .ws_inv = false,
            },
        },
    };
    // INMP441 L/R tied to GND outputs valid samples on the LEFT slot only
    std_cfg.slot_cfg.slot_mask = I2S_STD_SLOT_LEFT;

    if (i2s_channel_init_std_mode(g_i2s_rx_chan, &std_cfg) != ESP_OK) {
        return false;
    }
    if (i2s_channel_enable(g_i2s_rx_chan) != ESP_OK) {
        return false;
    }

    // Discard initial DMA frames while INMP441 exits its ~83 ms power-on mute
    for (int i = 0; i < I2S_STARTUP_SKIP_CHUNKS; ++i) {
        size_t bytes_read = 0;
        i2s_channel_read(g_i2s_rx_chan, g_i2s_raw_chunk, sizeof(g_i2s_raw_chunk), &bytes_read, 200);
    }
    return true;
}

void taskTinyMLAudio(void* pvParameters) {
    (void)pvParameters;
    bool i2s_ok = initI2S_INMP441();
    yolo_smoother_init(&g_smoother);
    memset(g_audio_clip, 0, sizeof(g_audio_clip));

    float dc_prev_x = 0.0f;
    float dc_prev_y = 0.0f;
    bool calibrated_floor = false;
    uint8_t floor_chunks = 0;
    float floor_sum_rms = 0.0f;

    for (;;) {
        if (!i2s_ok) {
            vTaskDelay(pdMS_TO_TICKS(1000));
            continue;
        }

        // Slide 1500 ms audio ring buffer forward by 500 ms stride
        memmove(g_audio_clip,
                g_audio_clip + YOLO_AUDIO_STRIDE_SAMPLES,
                (YOLO_AUDIO_CLIP_SAMPLES - YOLO_AUDIO_STRIDE_SAMPLES) * sizeof(int16_t));

        size_t collected = 0;
        double sum_sq = 0.0;
        bool buzzer_contaminated = g_buzzer_phys_high;
        int16_t* dst = g_audio_clip + (YOLO_AUDIO_CLIP_SAMPLES - YOLO_AUDIO_STRIDE_SAMPLES);

        while (collected < YOLO_AUDIO_STRIDE_SAMPLES) {
            if (g_buzzer_phys_high) {
                buzzer_contaminated = true;
            }
            size_t want_samples = YOLO_AUDIO_STRIDE_SAMPLES - collected;
            if (want_samples > I2S_READ_CHUNK_SAMPLES) {
                want_samples = I2S_READ_CHUNK_SAMPLES;
            }
            size_t bytes_read = 0;
            esp_err_t err = i2s_channel_read(g_i2s_rx_chan,
                                             g_i2s_raw_chunk,
                                             want_samples * sizeof(int32_t),
                                             &bytes_read,
                                             200);
            size_t samples_read = bytes_read / sizeof(int32_t);
            if (err != ESP_OK || samples_read == 0) {
                vTaskDelay(pdMS_TO_TICKS(10));
                continue;
            }

            for (size_t i = 0; i < samples_read; ++i) {
                // Convert 24-bit left-aligned PCM in 32-bit slot to 16-bit scale
                float x = (float)(g_i2s_raw_chunk[i] >> 8) * (1.0f / 256.0f);
                // 1st-order DC-blocking high-pass filter (R = 0.995 -> fc ~ 12.8 Hz)
                float y = x - dc_prev_x + 0.995f * dc_prev_y;
                dc_prev_x = x;
                dc_prev_y = y;

                float scaled = y * INMP441_DIGITAL_GAIN;
                if (scaled > 32767.0f) scaled = 32767.0f;
                if (scaled < -32768.0f) scaled = -32768.0f;

                int16_t s16 = (int16_t)scaled;
                dst[collected + i] = s16;
                sum_sq += (double)s16 * (double)s16;
            }
            collected += samples_read;
        }

        float rms = sqrtf((float)(sum_sq / (double)YOLO_AUDIO_STRIDE_SAMPLES));
        if (!calibrated_floor) {
            floor_sum_rms += rms;
            floor_chunks++;
            if (floor_chunks >= 2) {
                float avg_floor = floor_sum_rms / (float)floor_chunks;
                if (avg_floor < 25.0f) avg_floor = 25.0f;
                if (avg_floor > 110.0f) avg_floor = 110.0f;
                g_noise_floor_rms = avg_floor;
                calibrated_floor = true;
            }
        } else if (rms >= 15.0f && rms < g_noise_floor_rms) {
            // Gently recover downward if room was noisy at boot (e.g. talking/fan)
            g_noise_floor_rms = 0.90f * g_noise_floor_rms + 0.10f * rms;
            if (g_noise_floor_rms < 25.0f) g_noise_floor_rms = 25.0f;
        }

        float probs[YOLO_NUM_CLASSES] = {0.0f, 0.0f, 1.0f};
        float conf = 0.0f;
        int raw_cls = 2;
        const char* stable_label = YOLO_AUDIO_LABELS[g_smoother.last_stable_class];

        bool freeze_for_buzzer = false;
        portENTER_CRITICAL(&g_state_mux);
        freeze_for_buzzer = buzzer_contaminated && g_outputs.buzzer_state &&
                            (g_gas_ppm < GAS_DANGER_PPM) && (g_temp_c < 55.0f);
        portEXIT_CRITICAL(&g_state_mux);

        int64_t t0_us = esp_timer_get_time();
        if (!freeze_for_buzzer) {
            raw_cls = yolo_audio_infer_clip_1500ms(g_audio_clip, probs, &conf);
            stable_label = yolo_smoother_update_ex(&g_smoother, probs, rms, g_noise_floor_rms);
        } else {
            conf = g_audio_conf;
            probs[0] = g_smoother.ema_probs[0];
            probs[1] = g_smoother.ema_probs[1];
            probs[2] = g_smoother.ema_probs[2];
        }
        int64_t t1_us = esp_timer_get_time();

        float infer_ms = (float)(t1_us - t0_us) / 1000.0f;
        bool debug = false;
        float min_ms = 0.0f, max_ms = 0.0f, avg_ms = 0.0f;
        uint32_t count = 0;
        const char* cur_state_str = g_outputs.status_str ? g_outputs.status_str : "SAFE";
        const char* cur_reason_str = g_outputs.reason_str ? g_outputs.reason_str : "normal";
        float d_gas = 0.0f, d_temp = 0.0f, d_gas15 = 0.0f, mono = 0.0f;

        portENTER_CRITICAL(&g_state_mux);
        strncpy(g_audio_event, stable_label, sizeof(g_audio_event) - 1);
        g_audio_event[sizeof(g_audio_event) - 1] = '\0';
        g_audio_conf = conf;
        g_audio_rms = rms;
        g_audio_gas_prob = g_smoother.ema_probs[1];
        g_audio_smoke_prob = g_smoother.ema_probs[0];
        g_audio_streak_s = 0.5f * (float)g_smoother.consecutive_danger;
        d_gas = g_gas_delta_ppm;
        d_temp = g_temp_delta_c;
        d_gas15 = g_gas_delta_15s;
        mono = g_gas_mono;
        if (!freeze_for_buzzer) {
            g_infer_last_ms = infer_ms;
            if (infer_ms < g_infer_min_ms) g_infer_min_ms = infer_ms;
            if (infer_ms > g_infer_max_ms) g_infer_max_ms = infer_ms;
            g_infer_sum_ms += (double)infer_ms;
            g_infer_count++;
        }
        min_ms = (g_infer_count > 0) ? g_infer_min_ms : 0.0f;
        max_ms = g_infer_max_ms;
        count = g_infer_count;
        avg_ms = (count > 0) ? (float)(g_infer_sum_ms / (double)count) : 0.0f;
        debug = g_debug_enabled;
        portEXIT_CRITICAL(&g_state_mux);

        if (debug) {
            const char* raw_label = (raw_cls >= 0 && raw_cls < YOLO_NUM_CLASSES)
                                        ? YOLO_AUDIO_LABELS[raw_cls]
                                        : "unknown";
            Serial.printf(
                "[TINYML] status=%s(%s) stable=%s raw=%s conf=%.2f infer_ms=%.2f (min=%.2f avg=%.2f max=%.2f n=%lu) rms=%.0f(flr=%.0f) probs=[smk=%.2f,gas=%.2f,nrm=%.2f] streak=%d dGas=%+.0f d15=%+.0f mono=%.2f dTemp=%+.1f%s\n",
                cur_state_str,
                cur_reason_str,
                stable_label,
                raw_label,
                conf,
                infer_ms,
                min_ms,
                avg_ms,
                max_ms,
                (unsigned long)count,
                rms,
                g_noise_floor_rms,
                probs[0],
                probs[1],
                probs[2],
                g_smoother.consecutive_danger,
                (double)d_gas,
                (double)d_gas15,
                (double)mono,
                (double)d_temp,
                freeze_for_buzzer ? " [BUZZ_GUARD]" : ""
            );
        }
    }
}

// ---------------------- Local Reflex Control & Hardware Drive ---------------
#define TREND_HIST_LEN 16

static float median3f(float a, float b, float c) {
    if (a > b) { float t = a; a = b; b = t; }
    if (b > c) { float t = b; b = c; c = t; }
    if (a > b) { float t = a; a = b; b = t; }
    return b;
}

static void applyActuators() {
    static bool prev_any_danger = false;
    static bool prev_any_warn = false;
    static uint32_t last_hist_ms = 0;
    static float hist_raw_temp[TREND_HIST_LEN];
    static float hist_raw_gas[TREND_HIST_LEN];
    static float hist_med_temp[TREND_HIST_LEN];
    static float hist_med_gas[TREND_HIST_LEN];
    static uint8_t hist_head = 0;
    static bool hist_init = false;
    static uint32_t last_seen_rx_cnt = 0;
    static uint8_t mq_fault_streak = 0;
    static uint32_t downgrade_since_ms = 0;
    static uint8_t latched_state = SAFETY_STATE_SAFE;
    static uint32_t buzzer_cycle_start_ms = 0;
    static uint8_t prev_state = 255;
    static bool prev_fan = false;
    static bool prev_buz = false;
    static bool prev_tv1_online = false;
    static char prev_audio[24] = "";

    SafetySystemInputs in = {};
    uint32_t now = millis();
    bool tv1_online = false;
    uint32_t rx_cnt = 0;
    bool reset_hist = false;

    portENTER_CRITICAL(&g_state_mux);
    tv1_online = isTv1OnlineLocked(now);
    rx_cnt = g_espnow_rx_count;
    reset_hist = g_reset_history_req;
    g_reset_history_req = false;
    // Life-safety fail-safe: if TV1 goes offline, clear stale TV1 buzzer mute
    if (prev_tv1_online && !tv1_online) {
        g_tv1_mute_buz = false;
    }
    bool temp_valid       = g_temp_valid;
    in.temperature        = temp_valid ? g_temp_c : TV1_TEMP_FALLBACK_C;
    in.gas_ppm            = g_gas_ppm;
    in.ble_present        = g_ble_present;
    in.tv1_force_fan      = g_tv1_force_fan;
    in.tv1_mute_buzzer    = g_tv1_mute_buz;
    in.tv2_override_fan   = g_tv2_override_fan;
    in.tv2_force_fan      = g_tv2_force_fan;
    in.tv2_mute_buzzer    = g_tv2_mute_buz;
    in.tv2_override_buzzer = g_tv2_override_buzzer;
    in.tv2_force_buzzer   = g_tv2_force_buzzer;
    in.local_mute_switch  = false;
    in.audio_gas_prob     = g_audio_gas_prob;
    in.audio_smoke_prob   = g_audio_smoke_prob;
    in.audio_streak_s     = g_audio_streak_s;
    in.has_fusion_context = true;
    strncpy(in.audio_event, g_audio_event, sizeof(in.audio_event) - 1);
    in.audio_event[sizeof(in.audio_event) - 1] = '\0';
    portEXIT_CRITICAL(&g_state_mux);

    if (reset_hist) {
        hist_init = false;
        mq_fault_streak = 0;
        downgrade_since_ms = 0;
        latched_state = SAFETY_STATE_SAFE;
    }

    bool should_push = false;
    if (!hist_init) {
        for (int i = 0; i < TREND_HIST_LEN; ++i) {
            hist_raw_temp[i] = in.temperature;
            hist_raw_gas[i]  = (float)in.gas_ppm;
            hist_med_temp[i] = in.temperature;
            hist_med_gas[i]  = (float)in.gas_ppm;
        }
        hist_head = 0;
        hist_init = true;
        last_hist_ms = now;
        last_seen_rx_cnt = rx_cnt;
    } else {
        // Packet-synced 1 Hz sampling with 1150ms fallback (above TV1's 1000ms interval)
        // Guarantees 1-second transient MQ-2 spikes enter the buffer strictly ONCE.
        bool new_pkt = (rx_cnt != last_seen_rx_cnt);
        uint32_t elapsed_hist = now - last_hist_ms;
        uint32_t fallback_ms = tv1_online ? 1150UL : 1000UL;
        bool gas_step_jump = fabsf((float)in.gas_ppm - hist_raw_gas[hist_head]) >= 30.0f;
        should_push = (elapsed_hist >= fallback_ms) ||
                      (new_pkt && (elapsed_hist >= 500UL || gas_step_jump));
        if (should_push) {
            last_hist_ms = now;
            last_seen_rx_cnt = rx_cnt;
            uint8_t next_head = (uint8_t)((hist_head + 1U) % TREND_HIST_LEN);
            hist_raw_temp[next_head] = in.temperature;
            hist_raw_gas[next_head]  = (float)in.gas_ppm;

            float g0 = hist_raw_gas[next_head];
            float g1 = hist_raw_gas[hist_head];
            float g2 = hist_raw_gas[(hist_head + TREND_HIST_LEN - 1U) % TREND_HIST_LEN];
            hist_med_gas[next_head] = median3f(g0, g1, g2);

            float t0 = hist_raw_temp[next_head];
            float t1 = hist_raw_temp[hist_head];
            float t2 = hist_raw_temp[(hist_head + TREND_HIST_LEN - 1U) % TREND_HIST_LEN];
            hist_med_temp[next_head] = median3f(t0, t1, t2);

            hist_head = next_head;

            if (in.gas_ppm == 0 || in.gas_ppm >= 4950) {
                if (mq_fault_streak < 10) mq_fault_streak++;
            } else {
                mq_fault_streak = 0;
            }
        }
    }

    float gas_med3  = hist_med_gas[hist_head];
    float temp_med3 = temp_valid ? hist_med_temp[hist_head] : TV1_TEMP_FALLBACK_C;
    uint8_t idx_4s  = (uint8_t)((hist_head + TREND_HIST_LEN - 4U) % TREND_HIST_LEN);
    uint8_t idx_15s = (uint8_t)((hist_head + 1U) % TREND_HIST_LEN); // oldest of 16 = 15s ago

    in.temp_delta_c  = temp_valid ? (temp_med3 - hist_med_temp[idx_4s]) : 0.0f;
    in.gas_delta_ppm = gas_med3 - hist_med_gas[idx_4s];
    in.gas_delta_15s = gas_med3 - hist_med_gas[idx_15s];

    int rising_steps = 0;
    for (uint8_t k = 0; k < 4U; ++k) {
        uint8_t cur  = (uint8_t)((hist_head + TREND_HIST_LEN - k) % TREND_HIST_LEN);
        uint8_t prev = (uint8_t)((hist_head + TREND_HIST_LEN - k - 1U) % TREND_HIST_LEN);
        if ((hist_med_gas[cur] - hist_med_gas[prev]) >= 1.5f) {
            rising_steps++;
        }
    }
    in.gas_monotonic    = 0.25f * (float)rising_steps;
    in.gas_med3_ppm     = gas_med3;
    in.temp_med3_c      = temp_med3;
    in.gas_baseline_ppm = g_gas_baseline;
    in.has_v2_trend     = true;

    safety_evaluate_actuators(&in, &g_outputs);

    // Anti-chattering release hysteresis: escalate immediately, hold boundary downgrades 2000ms
    if (g_outputs.safety_state >= latched_state) {
        latched_state = g_outputs.safety_state;
        downgrade_since_ms = 0;
    } else {
        bool near_boundary =
            (latched_state == SAFETY_STATE_CRITICAL && (gas_med3 >= 270.0f || temp_med3 >= 51.0f)) ||
            (latched_state == SAFETY_STATE_WARNING  && (gas_med3 >= 175.0f || temp_med3 >= 43.0f));
        if (near_boundary) {
            if (downgrade_since_ms == 0) downgrade_since_ms = now;
            if ((now - downgrade_since_ms) < 2000UL) {
                g_outputs.safety_state = latched_state;
                g_outputs.status_str   = SAFETY_STATE_NAMES[latched_state];
                bool muted = in.tv1_mute_buzzer || in.tv2_mute_buzzer || in.local_mute_switch;
                bool want_fan = (latched_state >= SAFETY_STATE_WARNING) || in.tv1_force_fan;
                bool want_buz = (latched_state == SAFETY_STATE_CRITICAL) && !muted;
                if (in.tv2_override_fan) want_fan = in.tv2_force_fan;
                if (in.tv2_override_buzzer) want_buz = in.tv2_force_buzzer;
                g_outputs.fan_state    = want_fan;
                g_outputs.buzzer_state = want_buz;
                g_outputs.alert_led    = (latched_state == SAFETY_STATE_CRITICAL);
            } else {
                latched_state = g_outputs.safety_state;
                downgrade_since_ms = 0;
            }
        } else {
            latched_state = g_outputs.safety_state;
            downgrade_since_ms = 0;
        }
    }

    // Slow Adaptive MQ-2 Baseline EMA (tracks humidity/aging drift only during calm SAFE states)
    if (should_push &&
        g_outputs.safety_state == SAFETY_STATE_SAFE &&
        mq_fault_streak == 0 &&
        gas_med3 >= 70.0f && gas_med3 <= 165.0f &&
        fabsf(in.gas_delta_ppm) < 5.0f) {
        g_gas_baseline = 0.995f * g_gas_baseline + 0.005f * gas_med3;
        if (g_gas_baseline < 80.0f) g_gas_baseline = 80.0f;
        if (g_gas_baseline > 165.0f) g_gas_baseline = 165.0f;
    }

    portENTER_CRITICAL(&g_state_mux);
    g_temp_delta_c  = in.temp_delta_c;
    g_gas_delta_ppm = in.gas_delta_ppm;
    g_gas_delta_15s = in.gas_delta_15s;
    g_gas_mono      = in.gas_monotonic;
    g_mq_valid      = (mq_fault_streak < 3);
    portEXIT_CRITICAL(&g_state_mux);

    // Auto-rearm TV2 mute & temporary danger/warning fan-off override after hazard clears
    bool cur_any_warn = (g_outputs.safety_state >= SAFETY_STATE_WARNING);
    if (prev_any_danger && !g_outputs.alert_led) {
        portENTER_CRITICAL(&g_state_mux);
        g_tv2_mute_buz = false;
        portEXIT_CRITICAL(&g_state_mux);
    }
    if (prev_any_warn && !cur_any_warn) {
        portENTER_CRITICAL(&g_state_mux);
        if (g_tv2_override_fan && !g_tv2_force_fan) {
            g_tv2_override_fan = false;
        }
        portEXIT_CRITICAL(&g_state_mux);
    }
    prev_any_danger = g_outputs.alert_led;
    prev_any_warn = cur_any_warn;

    // Acoustic Buzzer Feedback Guard:
    // If hazard is audio-only / sub-300ppm, pulse 2400ms ON / 1600ms OFF
    // so the mic has clean 1.6s quiet windows to re-verify whether the sound stopped.
    // Manual TV2 button ON always drives the buzzer steadily so dashboard buttons respond cleanly.
    bool phys_buzzer = false;
    if (g_outputs.buzzer_state) {
        if (in.tv2_override_buzzer && in.tv2_force_buzzer) {
            phys_buzzer = true;
            buzzer_cycle_start_ms = now;
        } else if (gas_med3 >= GAS_DANGER_PPM || in.gas_ppm >= 650 || temp_med3 >= 55.0f) {
            phys_buzzer = true;
            buzzer_cycle_start_ms = now;
        } else {
            if (buzzer_cycle_start_ms == 0) buzzer_cycle_start_ms = now;
            uint32_t phase = (now - buzzer_cycle_start_ms) % 4000UL;
            phys_buzzer = (phase < 2400UL);
        }
    } else {
        buzzer_cycle_start_ms = 0;
    }
    g_buzzer_phys_high = phys_buzzer;

    digitalWrite(PIN_MOSFET_FAN, g_outputs.fan_state ? HIGH : LOW);
    digitalWrite(PIN_BUZZER,     phys_buzzer         ? HIGH : LOW);
#ifdef PIN_BLE_LED
    digitalWrite(PIN_BLE_LED,    g_outputs.ble_led   ? HIGH : LOW);
#endif

    // Trigger immediate Serial JSON log and immediate TV1 ESP-NOW ACK on state transitions
    bool actuator_changed = (prev_fan != g_outputs.fan_state) || (prev_buz != g_outputs.buzzer_state);
    if (prev_state != g_outputs.safety_state ||
        actuator_changed ||
        prev_tv1_online != tv1_online ||
        strcmp(prev_audio, g_audio_event) != 0) {
        prev_state = g_outputs.safety_state;
        prev_fan = g_outputs.fan_state;
        prev_buz = g_outputs.buzzer_state;
        prev_tv1_online = tv1_online;
        strncpy(prev_audio, g_audio_event, sizeof(prev_audio) - 1);
        prev_audio[sizeof(prev_audio) - 1] = '\0';
        g_emit_json_now = true;
        if (actuator_changed && tv1_online) {
            portENTER_CRITICAL(&g_state_mux);
            if (g_tv1_mac_known) {
                g_need_espnow_ack = true;
            }
            portEXIT_CRITICAL(&g_state_mux);
        }
    }
}

// ---------------------- Protocol 2 & Test Command Parser --------------------
static void printDeviceInfo() {
    uint16_t gas = 0;
    float temp = 0.0f;
    bool temp_valid = true;
    bool ble = false;
    int rssi = -127;
    int rssi_thresh = DEFAULT_BLE_RSSI_THRESH;
    char mac_prefix[20];
    char name_sub[32];
    uint32_t rx_cnt = 0;
    uint32_t lost_cnt = 0;
    uint32_t dup_cnt = 0;
    uint32_t bad_len = 0;
    uint32_t ack_ok = 0;
    uint32_t ack_fail = 0;
    uint32_t pkt_id = 0;
    bool tv1_online = false;
    bool tv1_mac_known = false;
    uint8_t tv1_mac[6] = {0};

    uint32_t now_ms = millis();
    portENTER_CRITICAL(&g_state_mux);
    gas = g_gas_ppm;
    temp = g_temp_c;
    temp_valid = g_temp_valid;
    ble = g_ble_present;
    rssi = g_last_ble_rssi;
    rssi_thresh = g_ble_rssi_thresh;
    strncpy(mac_prefix, g_ble_mac_prefix, sizeof(mac_prefix));
    strncpy(name_sub, g_ble_name_substr, sizeof(name_sub));
    rx_cnt = g_espnow_rx_count;
    lost_cnt = g_espnow_lost_count;
    dup_cnt = g_espnow_dup_count;
    bad_len = g_espnow_bad_len_cnt;
    ack_ok = g_espnow_ack_ok_cnt;
    ack_fail = g_espnow_ack_fail_cnt;
    pkt_id = g_last_pkt_id;
    tv1_online = isTv1OnlineLocked(now_ms);
    tv1_mac_known = g_tv1_mac_known;
    memcpy(tv1_mac, g_last_tv1_mac, 6);
    portEXIT_CRITICAL(&g_state_mux);

    float loss_pct = (rx_cnt + lost_cnt > 0U)
                         ? (100.0f * (float)lost_cnt / (float)(rx_cnt + lost_cnt))
                         : 0.0f;
    char tv1_mac_str[24] = "NONE";
    if (tv1_mac_known) {
        snprintf(tv1_mac_str, sizeof(tv1_mac_str), "%02X:%02X:%02X:%02X:%02X:%02X",
                 tv1_mac[0], tv1_mac[1], tv1_mac[2], tv1_mac[3], tv1_mac[4], tv1_mac[5]);
    }

    Serial.printf("[INFO] Board=%s | STA_MAC=%s | Flash=%luMB | PSRAM=%luKB\n",
                  BOARD_DISPLAY_NAME,
                  WiFi.macAddress().c_str(),
                  (unsigned long)(ESP.getFlashChipSize() / (1024UL * 1024UL)),
                  (unsigned long)(ESP.getPsramSize() / 1024UL));
    Serial.println("[INFO] Pins: " PIN_MAP_SUMMARY);
    Serial.printf("[INFO] TinyML: SR=%dHz Win=1000ms Stride=500ms Quant=INT8(%dB) SoftAGC=0.10(20x) Smk>=%.2f(3x) Gas>=%.2f(3x) EMA=0.72 Fusion=v2(12D-INT8+Simplex+Med3+15s) base=%.1f mq_valid=%s\n",
                  YOLO_AUDIO_SR, YOLO_MODEL_INT8_TOTAL_BYTES,
                  (double)YOLO_SMOKE_CONF_THRESHOLD, (double)YOLO_GAS_CONF_THRESHOLD,
                  (double)g_gas_baseline, g_mq_valid ? "true" : "false");
    Serial.printf("[INFO] BLE: present=%s last_rssi=%d thresh=%d ttl=%dms mac_prefix=\"%s\" name_substr=\"%s\"\n",
                  ble ? "true" : "false", rssi, rssi_thresh, BLE_PRESENCE_TTL_MS, mac_prefix, name_sub);
    Serial.printf("[INFO] Protocol1(ESP-NOW): ch=%d struct=%uB/%uB timeout=%lums tv1_online=%s tv1_mac=%s temp=%.1fC(valid=%s) gas=%uppm rx_count=%lu lost=%lu (%.2f%%) dup=%lu bad_len=%lu ack_ok=%lu ack_fail=%lu last_pkt_id=%lu\n",
                  TV3_ESPNOW_CHANNEL,
                  (unsigned int)sizeof(SensorPacket),
                  (unsigned int)sizeof(AckStatusPacket),
                  (unsigned long)TV1_OFFLINE_TIMEOUT_MS,
                  tv1_online ? "true" : "false",
                  tv1_mac_str,
                  (double)(temp_valid ? temp : TV1_TEMP_FALLBACK_C),
                  temp_valid ? "true" : "false",
                  (unsigned int)gas,
                  (unsigned long)rx_cnt, (unsigned long)lost_cnt, (double)loss_pct,
                  (unsigned long)dup_cnt, (unsigned long)bad_len,
                  (unsigned long)ack_ok, (unsigned long)ack_fail,
                  (unsigned long)pkt_id);
}

static void printPongJson() {
    uint32_t rx_cnt = 0;
    uint32_t lost_cnt = 0;
    uint32_t ack_ok = 0;
    uint32_t ack_fail = 0;
    bool tv1_online = false;
    uint32_t now_ms = millis();

    portENTER_CRITICAL(&g_state_mux);
    rx_cnt = g_espnow_rx_count;
    lost_cnt = g_espnow_lost_count;
    ack_ok = g_espnow_ack_ok_cnt;
    ack_fail = g_espnow_ack_fail_cnt;
    tv1_online = isTv1OnlineLocked(now_ms);
    portEXIT_CRITICAL(&g_state_mux);

    Serial.printf(
        "{\"type\":\"pong\",\"board\":\"%s\",\"mac\":\"%s\",\"channel\":%d,\"uptime_ms\":%lu,"
        "\"tv1_online\":%s,\"rx_count\":%lu,\"lost_count\":%lu,\"ack_ok\":%lu,\"ack_fail\":%lu}\n",
        BOARD_DISPLAY_NAME,
        WiFi.macAddress().c_str(),
        TV3_ESPNOW_CHANNEL,
        (unsigned long)now_ms,
        tv1_online ? "true" : "false",
        (unsigned long)rx_cnt,
        (unsigned long)lost_cnt,
        (unsigned long)ack_ok,
        (unsigned long)ack_fail
    );
}

static void runHardwareCheck() {
    Serial.printf("[TEST_HW] Step 1: MKE-M06 MOSFET Fan ON (GPIO%d=HIGH) for 1000 ms...\n", (int)PIN_MOSFET_FAN);
    digitalWrite(PIN_BUZZER, LOW);
    digitalWrite(PIN_MOSFET_FAN, HIGH);
    delay(1000);
    digitalWrite(PIN_MOSFET_FAN, LOW);
    delay(200);

    Serial.printf("[TEST_HW] Step 2: MKE-M03 Active Buzzer ON (GPIO%d=HIGH) for 300 ms...\n", (int)PIN_BUZZER);
    digitalWrite(PIN_BUZZER, HIGH);
    delay(300);
    digitalWrite(PIN_BUZZER, LOW);
    Serial.printf("[TEST_HW] Done. Both GPIO%d & GPIO%d returned to LOW.\n", (int)PIN_MOSFET_FAN, (int)PIN_BUZZER);
}

static void processSerialLine(char* line) {
    // Trim leading & trailing whitespace
    while (*line == ' ' || *line == '\t') ++line;
    size_t len = strlen(line);
    while (len > 0 && (line[len - 1] == ' ' || line[len - 1] == '\t')) {
        line[--len] = '\0';
    }
    if (len == 0) return;

    bool curr_danger = g_outputs.alert_led;
    bool curr_fan_auto_on = (g_outputs.safety_state >= SAFETY_STATE_WARNING) || g_tv1_force_fan;

    auto applyTv2FanCmd = [&](bool is_auto, bool val) {
        portENTER_CRITICAL(&g_state_mux);
        if (is_auto) {
            g_tv2_override_fan = false;
            g_tv2_force_fan = false;
        } else if (val) {
            g_tv2_override_fan = true;
            g_tv2_force_fan = true;
        } else {
            g_tv2_force_fan = false;
            g_tv2_override_fan = curr_fan_auto_on;
        }
        portEXIT_CRITICAL(&g_state_mux);
        g_emit_json_now = true;
    };

    auto applyTv2BuzzerCmd = [&](bool is_auto, bool val) {
        portENTER_CRITICAL(&g_state_mux);
        if (is_auto) {
            g_tv2_override_buzzer = false;
            g_tv2_force_buzzer = false;
            g_tv2_mute_buz = false;
        } else if (val) {
            g_tv2_override_buzzer = true;
            g_tv2_force_buzzer = true;
            g_tv2_mute_buz = false;
        } else {
            g_tv2_override_buzzer = false;
            g_tv2_force_buzzer = false;
            g_tv2_mute_buz = curr_danger;
        }
        portEXIT_CRITICAL(&g_state_mux);
        g_emit_json_now = true;
    };

    // 1. JSON command from PC Gateway (TV2 Protocol 2 + CoreIOT RPC / Shared Attributes)
    if (line[0] == '{') {
        static const char* const FAN_KEYS[] = {"cmd_fan", "fan_relay", "fan_state", "fan", "setFan"};
        static const char* const BUZ_KEYS[] = {"cmd_buzzer", "buzzer_alarm", "buzzer_state", "buzzer", "setBuzzer"};

        bool cmd_fan = false;
        bool cmd_buz = false;
        bool has_fan_auto = parseJsonAnyAuto(line, FAN_KEYS, sizeof(FAN_KEYS) / sizeof(FAN_KEYS[0]));
        bool has_fan = !has_fan_auto && parseJsonAnyBool(line, FAN_KEYS, sizeof(FAN_KEYS) / sizeof(FAN_KEYS[0]), &cmd_fan);

        bool has_buz_auto = parseJsonAnyAuto(line, BUZ_KEYS, sizeof(BUZ_KEYS) / sizeof(BUZ_KEYS[0]));
        bool has_buz = !has_buz_auto && parseJsonAnyBool(line, BUZ_KEYS, sizeof(BUZ_KEYS) / sizeof(BUZ_KEYS[0]), &cmd_buz);

        // Also support raw CoreIOT / ThingsBoard RPC format: {"method":"setFan","params":true}
        bool has_mute_rpc = false;
        bool mute_rpc_val = false;
        char rpc_method[48] = "";
        if (parseJsonStringField(line, "method", rpc_method, sizeof(rpc_method))) {
            const char* p_params = findJsonKeyValue(line, "params");
            if (p_params) {
                bool p_auto = (*p_params == '"' && strncasecmp(p_params + 1, "auto", 4) == 0 && p_params[5] == '"');
                bool p_val = false;
                bool p_has_bool = !p_auto && parseBoolToken(p_params, &p_val);
                if (!p_auto && !p_has_bool && *p_params == '{') {
                    static const char* const INNER_KEYS[] = {"value", "state", "enabled", "status"};
                    p_auto = parseJsonAnyAuto(p_params, INNER_KEYS, sizeof(INNER_KEYS) / sizeof(INNER_KEYS[0]));
                    if (!p_auto) {
                        p_has_bool = parseJsonAnyBool(p_params, INNER_KEYS, sizeof(INNER_KEYS) / sizeof(INNER_KEYS[0]), &p_val);
                    }
                }

                if (containsIgnoreCase(rpc_method, "fan") || containsIgnoreCase(rpc_method, "relay")) {
                    if (p_auto) { has_fan_auto = true; has_fan = false; }
                    else if (p_has_bool) { has_fan = true; cmd_fan = p_val; }
                } else if (containsIgnoreCase(rpc_method, "mute")) {
                    if (p_has_bool) { has_mute_rpc = true; mute_rpc_val = p_val; }
                } else if (containsIgnoreCase(rpc_method, "buz") ||
                           containsIgnoreCase(rpc_method, "alarm") ||
                           containsIgnoreCase(rpc_method, "siren")) {
                    if (p_auto) { has_buz_auto = true; has_buz = false; }
                    else if (p_has_bool) { has_buz = true; cmd_buz = p_val; }
                }
            }
        }

        if (has_fan_auto || has_fan) {
            applyTv2FanCmd(has_fan_auto, cmd_fan);
        }
        if (has_buz_auto || has_buz) {
            applyTv2BuzzerCmd(has_buz_auto, cmd_buz);
        } else if (has_mute_rpc) {
            portENTER_CRITICAL(&g_state_mux);
            g_tv2_override_buzzer = false;
            g_tv2_force_buzzer = false;
            g_tv2_mute_buz = mute_rpc_val;
            portEXIT_CRITICAL(&g_state_mux);
            g_emit_json_now = true;
        }
        if (g_debug_enabled && (has_fan_auto || has_fan || has_buz_auto || has_buz || has_mute_rpc)) {
            Serial.printf("[CMD] JSON applied: %s\n", line);
        }
        return;
    }

    // 2. Short string commands from PC Gateway (TV2 Protocol 2)
    if (strcasecmp(line, "CMD:PING") == 0) {
        printPongJson();
        return;
    }
    if (strcasecmp(line, "CMD:FAN_ON") == 0 || strcasecmp(line, "FAN_ON") == 0) {
        applyTv2FanCmd(false, true);
        return;
    }
    if (strcasecmp(line, "CMD:FAN_OFF") == 0 || strcasecmp(line, "FAN_OFF") == 0) {
        applyTv2FanCmd(false, false);
        return;
    }
    if (strcasecmp(line, "CMD:FAN_AUTO") == 0 || strcasecmp(line, "FAN_AUTO") == 0) {
        applyTv2FanCmd(true, false);
        return;
    }
    if (strcasecmp(line, "CMD:BUZZER_ON") == 0 || strcasecmp(line, "BUZZER_ON") == 0) {
        applyTv2BuzzerCmd(false, true);
        return;
    }
    if (strcasecmp(line, "CMD:BUZZER_OFF") == 0 || strcasecmp(line, "BUZZER_OFF") == 0) {
        applyTv2BuzzerCmd(false, false);
        return;
    }
    if (strcasecmp(line, "CMD:BUZZER_AUTO") == 0 || strcasecmp(line, "BUZZER_AUTO") == 0) {
        applyTv2BuzzerCmd(true, false);
        return;
    }
    if (strcasecmp(line, "CMD:MUTE") == 0) {
        portENTER_CRITICAL(&g_state_mux);
        g_tv2_override_buzzer = false;
        g_tv2_force_buzzer = false;
        g_tv2_mute_buz = true;
        portEXIT_CRITICAL(&g_state_mux);
        g_emit_json_now = true;
        return;
    }
    if (strcasecmp(line, "CMD:UNMUTE") == 0) {
        portENTER_CRITICAL(&g_state_mux);
        g_tv2_override_buzzer = false;
        g_tv2_force_buzzer = false;
        g_tv2_mute_buz = false;
        portEXIT_CRITICAL(&g_state_mux);
        g_emit_json_now = true;
        return;
    }
    if (strcmp(line, "CMD:ESPNOW_RESET") == 0) {
        portENTER_CRITICAL(&g_state_mux);
        g_last_pkt_id = 0;
        g_espnow_rx_count = 0;
        g_espnow_lost_count = 0;
        g_espnow_dup_count = 0;
        g_espnow_bad_len_cnt = 0;
        g_espnow_ack_ok_cnt = 0;
        g_espnow_ack_fail_cnt = 0;
        g_espnow_has_rx = false;
        g_last_espnow_rx_ms = 0;
        portEXIT_CRITICAL(&g_state_mux);
        g_emit_json_now = true;
        return;
    }

    // 3. TV1 sensor simulation & hardware diagnostics (for independent TV3 testing)
    if (strncmp(line, "SIM:GAS=", 8) == 0) {
        long val = strtol(line + 8, nullptr, 10);
        if (val < 0) val = 0;
        if (val > 65535) val = 65535;
        portENTER_CRITICAL(&g_state_mux);
        g_gas_ppm = (uint16_t)val;
        portEXIT_CRITICAL(&g_state_mux);
        return;
    }
    if (strncmp(line, "SIM:TEMP=", 9) == 0) {
        float t = strtof(line + 9, nullptr);
        portENTER_CRITICAL(&g_state_mux);
        if (isValidTv1Temp(t)) {
            g_temp_c = t;
            g_temp_valid = true;
        } else {
            g_temp_valid = false;
        }
        portEXIT_CRITICAL(&g_state_mux);
        return;
    }
    if (strncmp(line, "SIM:TV1_FAN=", 12) == 0) {
        bool v = (atoi(line + 12) != 0);
        portENTER_CRITICAL(&g_state_mux);
        g_tv1_force_fan = v;
        portEXIT_CRITICAL(&g_state_mux);
        return;
    }
    if (strncmp(line, "SIM:TV1_MUTE=", 13) == 0) {
        bool v = (atoi(line + 13) != 0);
        portENTER_CRITICAL(&g_state_mux);
        g_tv1_mute_buz = v;
        portEXIT_CRITICAL(&g_state_mux);
        return;
    }
    if (strncmp(line, "SIM:TV1_PKT=", 12) == 0) {
        float t = 0.0f;
        unsigned int g = 0;
        int ff = 0, mb = 0;
        unsigned long pid = 0;
        int parsed = sscanf(line + 12, "%f,%u,%d,%d,%lu", &t, &g, &ff, &mb, &pid);
        if (parsed >= 4) {
            if (g > 65535U) g = 65535U;
            uint32_t now_ms = millis();
            portENTER_CRITICAL(&g_state_mux);
            if (isValidTv1Temp(t)) {
                g_temp_c = t;
                g_temp_valid = true;
            } else {
                g_temp_valid = false;
            }
            g_gas_ppm = (uint16_t)g;
            g_tv1_force_fan = (ff != 0);
            g_tv1_mute_buz = (mb != 0);
            uint32_t next_id = (parsed == 5) ? (uint32_t)pid : (g_last_pkt_id + 1U);
            if (g_espnow_has_rx) {
                if (next_id > g_last_pkt_id + 1U) {
                    uint32_t gap = next_id - g_last_pkt_id - 1U;
                    if (gap < 10000U) g_espnow_lost_count += gap;
                } else if (next_id == g_last_pkt_id) {
                    g_espnow_dup_count++;
                }
            }
            g_last_pkt_id = next_id;
            g_espnow_rx_count++;
            g_last_espnow_rx_ms = now_ms;
            g_espnow_has_rx = true;
            portEXIT_CRITICAL(&g_state_mux);
            g_emit_json_now = true;
        }
        return;
    }
    if (strncmp(line, "SIM:SENSORS=", 12) == 0) {
        float t = 0.0f;
        unsigned int g = 0;
        if (sscanf(line + 12, "%f,%u", &t, &g) == 2) {
            if (g > 65535U) g = 65535U;
            portENTER_CRITICAL(&g_state_mux);
            if (isValidTv1Temp(t)) {
                g_temp_c = t;
                g_temp_valid = true;
            } else {
                g_temp_valid = false;
            }
            g_gas_ppm = (uint16_t)g;
            portEXIT_CRITICAL(&g_state_mux);
        }
        return;
    }
    if (strncmp(line, "SIM:BLE=", 8) == 0) {
        const char* val = line + 8;
        portENTER_CRITICAL(&g_state_mux);
        if (strcmp(val, "AUTO") == 0) {
            g_ble_override = false;
        } else {
            g_ble_override = true;
            g_ble_override_val = (atoi(val) != 0);
            g_ble_present = g_ble_override_val;
        }
        portEXIT_CRITICAL(&g_state_mux);
        return;
    }
    if (strcmp(line, "SIM:RESET") == 0) {
        portENTER_CRITICAL(&g_state_mux);
        g_temp_c = TV1_TEMP_FALLBACK_C;
        g_temp_valid = true;
        g_gas_ppm = 120;
        g_ble_override = false;
        g_tv1_force_fan = false;
        g_tv1_mute_buz = false;
        g_tv2_override_fan = false;
        g_tv2_force_fan = false;
        g_tv2_mute_buz = false;
        g_tv2_override_buzzer = false;
        g_tv2_force_buzzer = false;
        g_gas_delta_ppm = 0.0f;
        g_temp_delta_c = 0.0f;
        g_gas_delta_15s = 0.0f;
        g_gas_mono = 0.0f;
        g_gas_baseline = 120.0f;
        g_mq_valid = true;
        g_reset_history_req = true;
        portEXIT_CRITICAL(&g_state_mux);
        return;
    }
    if (strcmp(line, "CMD:DEBUG_ON") == 0) {
        portENTER_CRITICAL(&g_state_mux);
        g_debug_enabled = true;
        portEXIT_CRITICAL(&g_state_mux);
        Serial.println("[DEBUG] Diagnostic logs ENABLED (TinyML + BLE).");
        return;
    }
    if (strcmp(line, "CMD:DEBUG_OFF") == 0) {
        portENTER_CRITICAL(&g_state_mux);
        g_debug_enabled = false;
        portEXIT_CRITICAL(&g_state_mux);
        Serial.println("[DEBUG] Diagnostic logs DISABLED (Pure Protocol 2 JSON).");
        return;
    }
    if (strcmp(line, "CMD:BENCH_RESET") == 0) {
        portENTER_CRITICAL(&g_state_mux);
        g_infer_last_ms = 0.0f;
        g_infer_min_ms = 99999.0f;
        g_infer_max_ms = 0.0f;
        g_infer_sum_ms = 0.0;
        g_infer_count = 0;
        portEXIT_CRITICAL(&g_state_mux);
        Serial.println("[BENCH] Inference latency stats reset.");
        return;
    }
    if (strncmp(line, "CMD:BLE_RSSI=", 13) == 0) {
        int val = atoi(line + 13);
        portENTER_CRITICAL(&g_state_mux);
        g_ble_rssi_thresh = val;
        portEXIT_CRITICAL(&g_state_mux);
        Serial.printf("[BLE] RSSI threshold set to %d dBm\n", val);
        return;
    }
    if (strncmp(line, "CMD:BLE_MAC=", 12) == 0) {
        portENTER_CRITICAL(&g_state_mux);
        strncpy(g_ble_mac_prefix, line + 12, sizeof(g_ble_mac_prefix) - 1);
        g_ble_mac_prefix[sizeof(g_ble_mac_prefix) - 1] = '\0';
        portEXIT_CRITICAL(&g_state_mux);
        Serial.printf("[BLE] MAC prefix filter set to \"%s\"\n", g_ble_mac_prefix);
        return;
    }
    if (strncmp(line, "CMD:BLE_NAME=", 13) == 0) {
        portENTER_CRITICAL(&g_state_mux);
        strncpy(g_ble_name_substr, line + 13, sizeof(g_ble_name_substr) - 1);
        g_ble_name_substr[sizeof(g_ble_name_substr) - 1] = '\0';
        portEXIT_CRITICAL(&g_state_mux);
        Serial.printf("[BLE] Name substring filter set to \"%s\"\n", g_ble_name_substr);
        return;
    }
    if (strcmp(line, "CMD:INFO") == 0) {
        printDeviceInfo();
        return;
    }
    if (strcmp(line, "CMD:TEST_HW") == 0) {
        runHardwareCheck();
        return;
    }
}

static void handleSerialCommands() {
    static char s_rx_buf[192];
    static size_t s_rx_len = 0;
    static bool s_rx_overflow = false;
    static int s_json_depth = 0;
    static bool s_json_in_str = false;
    static bool s_json_esc = false;
    static uint32_t s_rx_last_byte_ms = 0;

    auto resetRx = [&]() {
        s_rx_len = 0;
        s_rx_overflow = false;
        s_json_depth = 0;
        s_json_in_str = false;
        s_json_esc = false;
    };

    if (s_rx_overflow && Serial.available() == 0 && (millis() - s_rx_last_byte_ms > 500UL)) {
        resetRx();
    }

    while (Serial.available() > 0) {
        s_rx_last_byte_ms = millis();
        char c = (char)Serial.read();
        if (c == '\r' || c == '\n') {
            if (!s_rx_overflow && s_rx_len > 0) {
                s_rx_buf[s_rx_len] = '\0';
                processSerialLine(s_rx_buf);
            }
            resetRx();
            continue;
        }
        if (s_rx_len == 0 && (c == ' ' || c == '\t')) {
            continue;
        }
        if (!s_rx_overflow) {
            if (s_rx_len < sizeof(s_rx_buf) - 1) {
                s_rx_buf[s_rx_len++] = c;
                // Auto-dispatch balanced JSON objects immediately even if sender forgot '\n'
                if (s_rx_buf[0] == '{') {
                    if (s_json_in_str) {
                        if (s_json_esc) {
                            s_json_esc = false;
                        } else if (c == '\\') {
                            s_json_esc = true;
                        } else if (c == '"') {
                            s_json_in_str = false;
                        }
                    } else {
                        if (c == '"') {
                            s_json_in_str = true;
                        } else if (c == '{') {
                            s_json_depth++;
                        } else if (c == '}') {
                            s_json_depth--;
                            if (s_json_depth == 0) {
                                s_rx_buf[s_rx_len] = '\0';
                                processSerialLine(s_rx_buf);
                                resetRx();
                            }
                        }
                    }
                }
            } else {
                s_rx_overflow = true;
            }
        }
    }
}

// ---------------------- Setup & Main Loop -----------------------------------
void setup() {
    // Fail-safe first: force MOSFET (GPIO 4/8) and Active Buzzer (GPIO 5/9) LOW immediately
    digitalWrite(PIN_MOSFET_FAN, LOW);
    pinMode(PIN_MOSFET_FAN, OUTPUT);
    digitalWrite(PIN_MOSFET_FAN, LOW);

    digitalWrite(PIN_BUZZER, LOW);
    pinMode(PIN_BUZZER, OUTPUT);
    digitalWrite(PIN_BUZZER, LOW);

#ifdef PIN_BLE_LED
    pinMode(PIN_BLE_LED, OUTPUT);
    digitalWrite(PIN_BLE_LED, LOW);
#endif

    Serial.setRxBufferSize(1024);
    Serial.begin(TV3_SERIAL_BAUD);

    // Protocol 1: ESP-NOW init (STA mode, locked to TV3_ESPNOW_CHANNEL = 1 matching TV1 config.h)
    WiFi.mode(WIFI_STA);
    WiFi.disconnect();
    esp_wifi_set_channel(TV3_ESPNOW_CHANNEL, WIFI_SECOND_CHAN_NONE);
    if (esp_now_init() == ESP_OK) {
        esp_now_register_recv_cb(onEspNowRecv);
        esp_now_register_send_cb(onEspNowSent);
    }

    // Core 0: T03 BLE Presence Scanner
    xTaskCreatePinnedToCore(taskBleScanner, "BLE_T03", 6144, nullptr, 1, nullptr, 0);

    // Core 1: T04 INMP441 I2S DMA + TinyML Inference (priority 1 = fair time-slice with loopTask)
    xTaskCreatePinnedToCore(taskTinyMLAudio, "TinyML_T04", 20480, nullptr, 1, nullptr, 1);
}

static void emitTelemetryJson() {
    float temp = 0.0f;
    bool temp_valid = true;
    uint16_t gas = 0;
    bool ble = false;
    char audio_lbl[24];
    float p_gas = 0.0f;
    float p_smk = 0.0f;
    float streak_s = 0.0f;
    float d_gas = 0.0f;
    float d_temp = 0.0f;
    bool tv1_online = false;
    uint32_t pkt_id = 0;
    uint32_t now_ms = millis();

    portENTER_CRITICAL(&g_state_mux);
    temp = g_temp_c;
    temp_valid = g_temp_valid;
    gas = g_gas_ppm;
    ble = g_ble_present;
    p_gas = g_audio_gas_prob;
    p_smk = g_audio_smoke_prob;
    streak_s = g_audio_streak_s;
    d_gas = g_gas_delta_ppm;
    d_temp = g_temp_delta_c;
    tv1_online = isTv1OnlineLocked(now_ms);
    pkt_id = g_last_pkt_id;
    strncpy(audio_lbl, g_audio_event, sizeof(audio_lbl) - 1);
    audio_lbl[sizeof(audio_lbl) - 1] = '\0';
    portEXIT_CRITICAL(&g_state_mux);

    // Keep JSON audio_event aligned if fusion escalated via 3-frame gas/smoke cue
    if (strcmp(audio_lbl, "normal") == 0 && g_outputs.safety_state >= SAFETY_STATE_WARNING) {
        if (p_smk >= YOLO_SMOKE_CONF_THRESHOLD && streak_s >= 1.5f) {
            strncpy(audio_lbl, "smoke_alarm", sizeof(audio_lbl) - 1);
        } else if (p_gas >= 0.70f && streak_s >= 1.5f) {
            strncpy(audio_lbl, "gas_hissing", sizeof(audio_lbl) - 1);
        }
    }

    const char* status_lbl = g_outputs.status_str ? g_outputs.status_str : "SAFE";
    Serial.printf(
        "{\"temp\":%.1f,\"temp_valid\":%s,\"gas\":%u,\"ble_present\":%s,\"audio_event\":\"%s\","
        "\"status\":\"%s\",\"fan_state\":%s,\"buzzer_state\":%s,"
        "\"tv1_online\":%s,\"pkt_id\":%lu,\"d_gas\":%.1f,\"d_temp\":%.1f,"
        "\"audio_gas_prob\":%.2f,\"audio_smoke_prob\":%.2f}\n",
        (double)(temp_valid ? temp : TV1_TEMP_FALLBACK_C),
        temp_valid ? "true" : "false",
        (unsigned int)gas,
        ble ? "true" : "false",
        audio_lbl,
        status_lbl,
        g_outputs.fan_state ? "true" : "false",
        g_outputs.buzzer_state ? "true" : "false",
        tv1_online ? "true" : "false",
        (unsigned long)pkt_id,
        (double)d_gas,
        (double)d_temp,
        (double)p_gas,
        (double)p_smk
    );
}

void loop() {
    static uint32_t last_report_ms = 0;

    handleSerialCommands();
    applyActuators();

    // Send Protocol 1 AckStatusPacket back to TV1 with updated actuator states
    bool send_ack = false;
    uint8_t ack_mac[6] = {0};
    AckStatusPacket ack = {false, false};
    portENTER_CRITICAL(&g_state_mux);
    if (g_need_espnow_ack && g_tv1_mac_known) {
        g_need_espnow_ack = false;
        memcpy(ack_mac, g_last_tv1_mac, 6);
        ack.fan_is_on = g_outputs.fan_state;
        ack.buzzer_is_on = g_outputs.buzzer_state;
        send_ack = true;
    }
    portEXIT_CRITICAL(&g_state_mux);

    if (send_ack) {
        if (!esp_now_is_peer_exist(ack_mac)) {
            esp_now_peer_info_t peer = {};
            memcpy(peer.peer_addr, ack_mac, 6);
            peer.channel = TV3_ESPNOW_CHANNEL;
            peer.ifidx = WIFI_IF_STA;
            peer.encrypt = false;
            esp_now_add_peer(&peer);
        }
        esp_now_send(ack_mac, (const uint8_t*)&ack, sizeof(ack));
    }

    // Protocol 2: Event-driven instant JSON + periodic 1000 ms JSON over USB Serial
    uint32_t now = millis();
    if (g_emit_json_now || (now - last_report_ms >= TV3_SERIAL_REPORT_MS)) {
        g_emit_json_now = false;
        last_report_ms = now;
        emitTelemetryJson();
    }

    delay(15);
}
