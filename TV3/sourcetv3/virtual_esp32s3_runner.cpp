#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include "yolo_uno_audio_model.h"
#include "safety_controller.h"

namespace fs = std::filesystem;

// ============================================================================
// Virtual YoloUNO (ESP32-S3) Hardware & Protocol Emulator
// - Evaluates yolo_uno_audio_model.h (Stage 1 Audio TinyML) on held-out WAVs
// - Evaluates safety_fusion_model.h (Stage 2 5-Sensor Fusion TinyML)
// - Supports --timeline <sensor_timeline_debug.csv> for offline PC debug replay
// ============================================================================

struct SensorPacket {
    uint32_t packet_id;
    float temperature;
    uint16_t gas_ppm;
    bool cmd_force_fan;
    bool cmd_mute_buzzer;
};

struct AckStatusPacket {
    bool fan_is_on;
    bool buzzer_is_on;
};

static bool load_wav_pcm16_16k(const std::string& path, std::vector<int16_t>& out_samples) {
    std::ifstream f(path, std::ios::binary);
    if (!f.is_open()) return false;

    char riff[12];
    f.read(riff, 12);
    if (std::memcmp(riff, "RIFF", 4) != 0 || std::memcmp(riff + 8, "WAVE", 4) != 0) return false;

    uint16_t audio_fmt = 0, channels = 0, bits = 0;
    uint32_t sample_rate = 0;
    std::vector<int16_t> raw;

    while (f && !f.eof()) {
        char chunk_id[4];
        uint32_t chunk_size = 0;
        if (!f.read(chunk_id, 4)) break;
        if (!f.read(reinterpret_cast<char*>(&chunk_size), 4)) break;

        if (std::memcmp(chunk_id, "fmt ", 4) == 0 && chunk_size >= 16) {
            std::vector<uint8_t> fmt_buf(chunk_size);
            f.read(reinterpret_cast<char*>(fmt_buf.data()), chunk_size);
            std::memcpy(&audio_fmt, fmt_buf.data() + 0, 2);
            std::memcpy(&channels, fmt_buf.data() + 2, 2);
            std::memcpy(&sample_rate, fmt_buf.data() + 4, 4);
            std::memcpy(&bits, fmt_buf.data() + 14, 2);
        } else if (std::memcmp(chunk_id, "data", 4) == 0) {
            if (audio_fmt != 1 || channels != 1 || bits != 16 || sample_rate != 16000) {
                return false;
            }
            size_t n_samples = chunk_size / sizeof(int16_t);
            raw.resize(n_samples);
            f.read(reinterpret_cast<char*>(raw.data()), n_samples * sizeof(int16_t));
            break;
        } else {
            f.seekg(chunk_size + (chunk_size % 2), std::ios::cur);
        }
    }

    if (raw.empty()) return false;
    out_samples.assign(YOLO_AUDIO_CLIP_SAMPLES, 0);
    size_t copy_n = raw.size() < YOLO_AUDIO_CLIP_SAMPLES ? raw.size() : YOLO_AUDIO_CLIP_SAMPLES;
    std::memcpy(out_samples.data(), raw.data(), copy_n * sizeof(int16_t));
    return true;
}

static float compute_pcm_rms(const std::vector<int16_t>& pcm) {
    if (pcm.empty()) return 0.0f;
    double sum_sq = 0.0;
    for (int16_t s : pcm) {
        sum_sq += (double)s * (double)s;
    }
    return std::sqrt((float)(sum_sq / (double)pcm.size()));
}

static void run_test_suite(const std::string& test_root, const std::string& log_path) {
    int cm[3][3] = {{0, 0, 0}, {0, 0, 0}, {0, 0, 0}};
    int total = 0, correct = 0;
    double sum_ms = 0.0, min_ms = 1e9, max_ms = 0.0;

    std::ofstream logf(log_path);
    logf << "=== Virtual ESP32-S3 (YoloUNO) TinyML C++ Inference Log ===\n";
    logf << "Model: MFE 24-band (40-D) + MLP 40->" << YOLO_MLP_HIDDEN1 << "->" << YOLO_MLP_HIDDEN2
         << "->3 | Labels: smoke_alarm, gas_hissing, normal\n\n";

    std::vector<std::pair<int, std::string>> sample_files[3];
    for (int cls = 0; cls < 3; ++cls) {
        fs::path dir = fs::path(test_root) / YOLO_AUDIO_LABELS[cls];
        if (!fs::exists(dir)) continue;
        std::vector<std::string> files;
        for (const auto& entry : fs::directory_iterator(dir)) {
            if (entry.path().extension() == ".wav") {
                files.push_back(entry.path().string());
            }
        }
        std::sort(files.begin(), files.end());
        for (const auto& fp : files) sample_files[cls].push_back({cls, fp});
    }

    std::vector<std::pair<int, std::string>> all_items;
    for (int cls = 0; cls < 3; ++cls) {
        for (const auto& item : sample_files[cls]) all_items.push_back(item);
    }

    int bench50_total = 0, bench50_correct = 0;
    int per_cls_bench[3] = {0, 0, 0};
    const int bench_quota[3] = {17, 17, 16};

    for (const auto& item : all_items) {
        int true_cls = item.first;
        std::vector<int16_t> pcm;
        if (!load_wav_pcm16_16k(item.second, pcm)) continue;

        float probs[3] = {0};
        float conf = 0.0f;
        auto t0 = std::chrono::high_resolution_clock::now();
        int pred_cls = yolo_audio_infer_clip_1500ms(pcm.data(), probs, &conf);
        auto t1 = std::chrono::high_resolution_clock::now();
        double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

        total++;
        if (pred_cls == true_cls) correct++;
        cm[true_cls][pred_cls]++;
        sum_ms += ms;
        if (ms < min_ms) min_ms = ms;
        if (ms > max_ms) max_ms = ms;

        if (per_cls_bench[true_cls] < bench_quota[true_cls]) {
            per_cls_bench[true_cls]++;
            bench50_total++;
            if (pred_cls == true_cls) bench50_correct++;
        }

        logf << fs::path(item.second).filename().string()
             << " | true=" << YOLO_AUDIO_LABELS[true_cls]
             << " | pred=" << YOLO_AUDIO_LABELS[pred_cls]
             << " | conf=" << std::fixed << std::setprecision(3) << conf
             << " | latency=" << std::setprecision(3) << ms << "ms\n";
    }

    double full_acc = total > 0 ? (100.0 * correct / total) : 0.0;
    double mean_ms = total > 0 ? (sum_ms / total) : 0.0;
    double b50_acc = bench50_total > 0 ? (100.0 * bench50_correct / bench50_total) : 0.0;

    std::cout << "====================================================================\n";
    std::cout << "[VIRTUAL ESP32-S3] C++ TinyML Verification (yolo_uno_audio_model.h)\n";
    std::cout << "====================================================================\n";
    std::cout << "Held-Out Test Clips Evaluated : " << total << "\n";
    std::cout << "C++ Held-Out Test Accuracy    : " << std::fixed << std::setprecision(2) << full_acc
              << "% (" << correct << "/" << total << ")\n";
    std::cout << "50-Sample Ch.4 Benchmark Acc  : " << std::fixed << std::setprecision(2) << b50_acc
              << "% (" << bench50_correct << "/" << bench50_total << ")\n";
    std::cout << "C++ Inference Time (PC host)  : mean=" << std::setprecision(3) << mean_ms
              << " ms | min=" << min_ms << " ms | max=" << max_ms << " ms\n";
    std::cout << "Audio Model Footprint         : " << YOLO_MODEL_PARAM_COUNT << " params (REAL INT8: "
              << YOLO_MODEL_INT8_BYTES << " B weights+bias / " << YOLO_MODEL_INT8_TOTAL_BYTES
              << " B total vs " << (YOLO_MODEL_PARAM_COUNT * 4) << " B FP32)\n";
    std::cout << "Fusion Model Footprint (5-S)  : " << FUSION_PARAM_COUNT << " params (REAL INT8: "
              << FUSION_MODEL_INT8_BYTES << " B weights+bias / " << FUSION_MODEL_INT8_TOTAL
              << " B total vs " << (FUSION_PARAM_COUNT * 4) << " B FP32) [Adaptive Simplex Shield]\n";
    std::cout << "Confusion Matrix [smoke_alarm, gas_hissing, normal]:\n";
    for (int i = 0; i < 3; ++i) {
        std::cout << "  " << std::left << std::setw(12) << YOLO_AUDIO_LABELS[i]
                  << ": [" << std::setw(3) << cm[i][0] << ", " << std::setw(3) << cm[i][1] << ", " << std::setw(3) << cm[i][2] << "]\n";
    }
    logf << "\nSummary: Full Test Accuracy = " << full_acc << "% (" << correct << "/" << total
         << "), 50-Sample Benchmark = " << b50_acc << "% (" << bench50_correct << "/" << bench50_total << ")\n";
    logf.close();
}

static std::string find_verified_wav(const std::string& dir, int expected_cls) {
    if (!fs::exists(dir)) return "";
    std::vector<std::string> files;
    for (const auto& entry : fs::directory_iterator(dir)) {
        if (entry.path().extension() == ".wav") files.push_back(entry.path().string());
    }
    std::sort(files.begin(), files.end());
    for (const auto& fp : files) {
        std::vector<int16_t> pcm;
        if (!load_wav_pcm16_16k(fp, pcm)) continue;
        float probs[3] = {0}, conf = 0.0f;
        int pred = yolo_audio_infer_clip_1500ms(pcm.data(), probs, &conf);
        if (pred == expected_cls && conf >= 0.85f) return fp;
    }
    return files.empty() ? "" : files.front();
}

static void run_virtual_node_simulation(const std::string& test_root) {
    std::string wav_norm  = find_verified_wav((fs::path(test_root) / "normal").string(), 2);
    std::string wav_gas   = find_verified_wav((fs::path(test_root) / "gas_hissing").string(), 1);
    std::string wav_smoke = find_verified_wav((fs::path(test_root) / "smoke_alarm").string(), 0);

    std::cout << "\n====================================================================\n";
    std::cout << "[VIRTUAL ESP32-S3] 5-Sensor Multimodal Fusion Live Demo (SAFE->SUSPECT->WARNING->CRITICAL)\n";
    std::cout << "====================================================================\n";

    struct StepScenario {
        int step_idx;
        SensorPacket tv1_pkt;
        bool ble_present;
        std::string audio_file;
        std::string tv2_cmd;
        float gas_delta;
        float temp_delta;
        std::string note;
    };

    std::vector<StepScenario> steps = {
        {1, {101, 31.2f, 120, false, false}, true,  wav_norm,  "",           0.0f, 0.0f, "SAFE: Normal cooking, resident present"},
        {2, {102, 33.5f, 132, false, false}, true,  wav_gas,   "",           5.0f, 0.8f, "SUSPECT: Brief 0.5s hiss while cooking -> insufficient evidence"},
        {3, {103, 33.8f, 135, false, false}, true,  wav_gas,   "",           5.0f, 0.5f, "SUSPECT: 1.0s hiss while resident present & gas low -> still monitoring"},
        {4, {104, 34.0f, 215, false, false}, true,  wav_norm,  "",           25.0f,0.6f, "WARNING: Gas 215 ppm while present -> Fan ON only (Buzzer OFF)"},
        {5, {105, 34.2f, 185, false, false}, false, wav_gas,   "",           35.0f,0.4f, "CRITICAL: Resident left (BLE=false) + hiss/gas rising -> Fan + Buzzer ON"},
        {6, {106, 34.5f, 340, false, false}, false, wav_gas,   "",           80.0f,0.5f, "CRITICAL: Gas >= 300 ppm confirmed"},
        {7, {107, 34.6f, 350, false, false}, false, wav_gas,   "CMD:MUTE",   60.0f,0.3f, "CRITICAL + CMD:MUTE -> Buzzer muted, Fan stays ON"},
        {8, {108, 49.0f, 260, false, false}, true,  wav_smoke, "{\"cmd_fan\":true,\"cmd_buzzer\":true}", 20.0f, 6.5f, "CRITICAL: Smoke alarm + high temp"},
        {9, {109, 31.0f, 122, false, false}, true,  wav_norm,  "CMD:FAN_AUTO",-40.0f,-5.0f,"SAFE: Room ventilated, returns to normal (1/2)"},
        {10,{110, 30.5f, 118, false, false}, true,  wav_norm,  "",           -20.0f,-2.0f,"SAFE: Release hysteresis complete -> Fan & Buzzer OFF"}
    };

    YoloAudioSmoother smoother;
    yolo_smoother_init(&smoother);
    bool tv2_override_fan = false, tv2_force_fan = false, tv2_mute_buz = false;

    for (const auto& st : steps) {
        if (st.tv2_cmd == "CMD:MUTE") {
            tv2_mute_buz = true;
        } else if (st.tv2_cmd == "CMD:FAN_AUTO") {
            tv2_override_fan = false;
            tv2_mute_buz = false;
        } else if (st.tv2_cmd.find("\"cmd_fan\":true") != std::string::npos) {
            tv2_override_fan = true;
            tv2_force_fan = true;
            if (st.tv2_cmd.find("\"cmd_buzzer\":true") != std::string::npos) tv2_mute_buz = false;
        }

        std::vector<int16_t> pcm;
        const char* stable_audio = "normal";
        if (!st.audio_file.empty() && load_wav_pcm16_16k(st.audio_file, pcm)) {
            float probs[3] = {0}, conf = 0.0f;
            yolo_audio_infer_clip_1500ms(pcm.data(), probs, &conf);
            float rms = compute_pcm_rms(pcm);
            int reps = (st.step_idx == 5 || st.step_idx == 8 || st.step_idx == 10) ? 3 : 1;
            for (int r = 0; r < reps; ++r) {
                stable_audio = yolo_smoother_update_ex(&smoother, probs, rms, 60.0f);
            }
        }

        float streak_s = 0.5f * (float)smoother.consecutive_danger;

        SafetySystemInputs sin = {};
        sin.temperature       = st.tv1_pkt.temperature;
        sin.gas_ppm           = st.tv1_pkt.gas_ppm;
        sin.ble_present       = st.ble_present;
        sin.tv1_force_fan     = st.tv1_pkt.cmd_force_fan;
        sin.tv1_mute_buzzer   = st.tv1_pkt.cmd_mute_buzzer;
        sin.tv2_override_fan  = tv2_override_fan;
        sin.tv2_force_fan     = tv2_force_fan;
        sin.tv2_mute_buzzer   = tv2_mute_buz;
        sin.local_mute_switch = false;
        sin.audio_gas_prob    = smoother.ema_probs[1];
        sin.audio_smoke_prob  = smoother.ema_probs[0];
        sin.audio_streak_s    = streak_s;
        sin.gas_delta_ppm     = st.gas_delta;
        sin.temp_delta_c      = st.temp_delta;
        sin.has_fusion_context = true;
        std::strncpy(sin.audio_event, stable_audio, sizeof(sin.audio_event) - 1);

        SafetyActuatorOutputs sout = {};
        safety_evaluate_actuators(&sin, &sout);
        std::cout << "[step=" << st.step_idx << "] (" << st.note << ") [src="
                  << (sout.shield_triggered ? "SHIELD" : "MLP")
                  << ", mlp=" << SAFETY_STATE_NAMES[sout.mlp_raw_state] << "]\n";
        std::cout << "  Serial->TV2: {\"temp\":" << std::fixed << std::setprecision(1) << st.tv1_pkt.temperature
                  << ",\"gas\":" << st.tv1_pkt.gas_ppm
                  << ",\"ble_present\":" << (st.ble_present ? "true" : "false")
                  << ",\"audio_event\":\"" << stable_audio << "\""
                  << ",\"status\":\"" << sout.status_str << "\""
                  << ",\"fan_state\":" << (sout.fan_state ? "true" : "false")
                  << ",\"buzzer_state\":" << (sout.buzzer_state ? "true" : "false") << "}\n";
    }
}

struct TimelineRow {
    float time_sec;
    float temp_c;
    float gas_ppm;
    std::string ble_mode;
    std::string note;
};

static float median3f(float a, float b, float c) {
    if (a > b) { float t = a; a = b; b = t; }
    if (b > c) { float t = b; b = c; c = t; }
    if (a > b) { float t = a; a = b; b = t; }
    return b;
}

static int run_timeline_csv_replay(const std::string& csv_path) {
    std::ifstream f(csv_path);
    if (!f.is_open()) {
        std::cerr << "[ERR] Cannot open timeline CSV: " << csv_path << "\n";
        return 1;
    }

    std::vector<TimelineRow> rows;
    std::string line;
    bool header_seen = false;
    while (std::getline(f, line)) {
        if (line.empty() || line[0] == '#') continue;
        if (!header_seen && line.find("time_sec") != std::string::npos) {
            header_seen = true;
            continue;
        }
        std::stringstream ss(line);
        std::string c0, c1, c2, c3, c4;
        if (!std::getline(ss, c0, ',')) continue;
        if (!std::getline(ss, c1, ',')) continue;
        if (!std::getline(ss, c2, ',')) continue;
        std::getline(ss, c3, ',');
        std::getline(ss, c4);
        TimelineRow r;
        r.time_sec = std::stof(c0);
        r.temp_c = std::stof(c1);
        r.gas_ppm = std::stof(c2);
        r.ble_mode = c3.empty() ? "AUTO" : c3;
        r.note = c4;
        rows.push_back(r);
    }

    if (rows.empty()) {
        std::cerr << "[ERR] No keyframes parsed from " << csv_path << "\n";
        return 1;
    }

    std::cout << "====================================================================\n";
    std::cout << "[VIRTUAL TIMELINE REPLAY] " << csv_path << " (" << rows.size() << " keyframes)\n";
    std::cout << "====================================================================\n";

    float max_t = rows.back().time_sec;
    const int HIST_LEN = 16;
    float hist_raw_temp[HIST_LEN];
    float hist_raw_gas[HIST_LEN];
    float hist_med_temp[HIST_LEN];
    float hist_med_gas[HIST_LEN];
    for (int i = 0; i < HIST_LEN; ++i) {
        hist_raw_temp[i] = rows[0].temp_c;
        hist_raw_gas[i]  = rows[0].gas_ppm;
        hist_med_temp[i] = rows[0].temp_c;
        hist_med_gas[i]  = rows[0].gas_ppm;
    }
    int hist_head = 0;
    float gas_baseline = 120.0f;

    for (int t = 0; t <= (int)std::ceil(max_t) + 2; ++t) {
        float tf = (float)t;
        float temp_c = rows.back().temp_c;
        float gas_ppm = rows.back().gas_ppm;
        std::string ble_mode = rows.back().ble_mode;
        std::string note = rows.back().note;

        if (tf <= rows[0].time_sec) {
            temp_c = rows[0].temp_c;
            gas_ppm = rows[0].gas_ppm;
            ble_mode = rows[0].ble_mode;
            note = rows[0].note;
        } else {
            for (size_t i = 0; i + 1 < rows.size(); ++i) {
                if (tf >= rows[i].time_sec && tf <= rows[i + 1].time_sec) {
                    float dt = rows[i + 1].time_sec - rows[i].time_sec;
                    float a = (dt > 0.0f) ? ((tf - rows[i].time_sec) / dt) : 0.0f;
                    temp_c = rows[i].temp_c + a * (rows[i + 1].temp_c - rows[i].temp_c);
                    gas_ppm = rows[i].gas_ppm + a * (rows[i + 1].gas_ppm - rows[i].gas_ppm);
                    ble_mode = rows[i].ble_mode;
                    note = rows[i].note;
                    break;
                }
            }
        }

        bool ble_present = (ble_mode == "0") ? false : true;
        int next_head = (hist_head + 1) % HIST_LEN;
        hist_raw_temp[next_head] = temp_c;
        hist_raw_gas[next_head]  = gas_ppm;
        float gas_med3  = median3f(hist_raw_gas[next_head], hist_raw_gas[hist_head], hist_raw_gas[(hist_head + HIST_LEN - 1) % HIST_LEN]);
        float temp_med3 = median3f(hist_raw_temp[next_head], hist_raw_temp[hist_head], hist_raw_temp[(hist_head + HIST_LEN - 1) % HIST_LEN]);
        hist_med_gas[next_head]  = gas_med3;
        hist_med_temp[next_head] = temp_med3;
        hist_head = next_head;

        int idx_4s  = (hist_head + HIST_LEN - 4) % HIST_LEN;
        int idx_15s = (hist_head + 1) % HIST_LEN;
        float d_temp    = temp_med3 - hist_med_temp[idx_4s];
        float d_gas_4s  = gas_med3 - hist_med_gas[idx_4s];
        float d_gas_15s = gas_med3 - hist_med_gas[idx_15s];
        int rising_steps = 0;
        for (int k = 0; k < 4; ++k) {
            int cur  = (hist_head + HIST_LEN - k) % HIST_LEN;
            int prev = (hist_head + HIST_LEN - k - 1) % HIST_LEN;
            if ((hist_med_gas[cur] - hist_med_gas[prev]) >= 1.5f) rising_steps++;
        }
        float gas_mono = 0.25f * (float)rising_steps;

        // Simulate realistic brief cooking sizzle at t=9..10s to verify SUSPECT
        float p_gas = 0.05f, p_smk = 0.02f, streak_s = 0.0f;
        const char* audio_lbl = "normal";
        if (t == 9 || t == 10) {
            p_gas = 0.78f;
            streak_s = (t == 9) ? 0.5f : 1.0f;
        }

        SafetySystemInputs sin = {};
        sin.temperature        = temp_c;
        sin.gas_ppm            = (uint16_t)std::round(gas_ppm);
        sin.ble_present        = ble_present;
        sin.audio_gas_prob     = p_gas;
        sin.audio_smoke_prob   = p_smk;
        sin.audio_streak_s     = streak_s;
        sin.gas_delta_ppm      = d_gas_4s;
        sin.temp_delta_c       = d_temp;
        sin.has_fusion_context = true;
        sin.gas_med3_ppm       = gas_med3;
        sin.temp_med3_c        = temp_med3;
        sin.gas_delta_15s      = d_gas_15s;
        sin.gas_monotonic      = gas_mono;
        sin.gas_baseline_ppm   = gas_baseline;
        sin.has_v2_trend       = true;
        std::strncpy(sin.audio_event, audio_lbl, sizeof(sin.audio_event) - 1);

        SafetyActuatorOutputs sout = {};
        safety_evaluate_actuators(&sin, &sout);

        if (sout.safety_state == SAFETY_STATE_SAFE && gas_med3 >= 70.0f && gas_med3 <= 165.0f && std::fabs(d_gas_4s) < 5.0f) {
            gas_baseline = 0.995f * gas_baseline + 0.005f * gas_med3;
        }

        std::cout << "[t=" << std::setw(2) << t << "s] "
                  << "{\"temp\":" << std::fixed << std::setprecision(1) << temp_c
                  << ",\"gas\":" << (int)std::round(gas_ppm)
                  << ",\"med3\":" << (int)std::round(gas_med3)
                  << ",\"d4\":" << std::setprecision(1) << d_gas_4s
                  << ",\"mono\":" << std::setprecision(2) << gas_mono
                  << ",\"ble_present\":" << (ble_present ? "true" : "false")
                  << ",\"status\":\"" << sout.status_str << "\""
                  << ",\"fan_state\":" << (sout.fan_state ? "true" : "false")
                  << ",\"buzzer_state\":" << (sout.buzzer_state ? "true" : "false")
                  << ",\"spike_filtered\":" << (sout.spike_filtered ? "true" : "false")
                  << ",\"reason\":\"" << (sout.reason_str ? sout.reason_str : "normal") << "\"}"
                  << "  # " << note << "\n";
    }
    return 0;
}

static bool run_wokwi_7_testcase_verification() {
    std::cout << "\n====================================================================\n";
    std::cout << "[VIRTUAL ESP32-S3] Multimodal Safety Logic v2 (18 Test-Case Suite)\n";
    std::cout << "====================================================================\n";

    struct WokwiTestCase {
        const char* id;
        const char* desc;
        int gpio14_sw_ble;
        uint16_t raw_gas_ppm;
        float gas_med3_ppm;
        float temp_c;
        float d_gas_4s;
        float d_temp_4s;
        float d_gas_15s;
        float gas_mono;
        int gpio12_sw_audio_gas;
        int gpio13_sw_audio_smoke;
        int gpio17_sw_mute;
        int sim_frames;
        const char* exp_audio;
        const char* exp_status;
        bool exp_ble_led;
        bool exp_fan_relay;
        bool exp_buzzer;
        bool exp_alert_led;
        bool exp_spike_filtered;
    };

    std::vector<WokwiTestCase> cases = {
        {"TC1",  "Normal + Resident Present",                   1, 120, 120.0f, 29.5f,  0.0f,  0.0f,  0.0f, 0.00f, 0, 0, 0, 4, "normal",      "SAFE",     true,  false, false, false, false},
        {"TC2",  "Resident Away (BLE=0)",                       0, 120, 120.0f, 29.5f,  0.0f,  0.0f,  0.0f, 0.00f, 0, 0, 0, 4, "normal",      "SAFE",     false, false, false, false, false},
        {"TC3",  "Brief Hiss 0.5s (SUSPECT)",                   1, 130, 130.0f, 32.0f,  0.0f,  0.0f,  0.0f, 0.00f, 1, 0, 0, 1, "normal",      "SUSPECT",  true,  false, false, false, false},
        {"TC4",  "MQ-2 Moderate 220ppm (WARNING)",              1, 220, 220.0f, 33.0f,  0.0f,  0.0f,  0.0f, 0.00f, 0, 0, 0, 4, "normal",      "WARNING",  true,  true,  false, false, false},
        {"TC5",  "Fake/Audio-Only Hiss (Anti-Spoof->WARN)",     0, 120, 120.0f, 30.0f,  0.0f,  0.0f,  0.0f, 0.00f, 1, 0, 0, 5, "gas_hissing", "WARNING",  false, true,  false, false, false},
        {"TC6",  "Cross-Verified Real Leak (Gas190+Hiss)",      1, 190, 190.0f, 32.0f,  0.0f,  0.0f,  0.0f, 0.00f, 1, 0, 0, 4, "gas_hissing", "CRITICAL", true,  true,  true,  true,  false},
        {"TC7",  "Mute Switch Pressed (T07)",                   1, 190, 190.0f, 32.0f,  0.0f,  0.0f,  0.0f, 0.00f, 1, 0, 1, 4, "gas_hissing", "CRITICAL", true,  true,  false, true,  false},
        {"TC8",  "MQ-2 Gas >= 300 ppm Sustained (Hard Shield)", 0, 450, 450.0f, 31.0f,  0.0f,  0.0f,  0.0f, 0.00f, 0, 0, 0, 4, "normal",      "CRITICAL", false, true,  true,  true,  false},
        {"TC9",  "Cross-Verified Smoke Alarm + High Temp",      1, 130, 130.0f, 48.5f,  0.0f,  0.0f,  0.0f, 0.00f, 0, 1, 0, 4, "smoke_alarm", "CRITICAL", true,  true,  true,  true,  false},
        {"TC10", "Restored Safe Normal State",                  1, 115, 115.0f, 30.0f,  0.0f,  0.0f,  0.0f, 0.00f, 0, 0, 0, 4, "normal",      "SAFE",     true,  false, false, false, false},
        // v2 Advanced Trend, Spike Rejection & Full Anti-Spoofing Cases:
        {"TC11", "1s Alcohol Spike 315ppm (Median3 Filtered)",  1, 315, 122.0f, 30.0f,  2.0f,  0.0f,  2.0f, 0.25f, 0, 0, 0, 4, "normal",      "SAFE",     true,  false, false, false, true },
        {"TC12", "Early Monotonic Leak 180ppm (BLE=1 -> WARN)", 1, 185, 180.0f, 31.0f, 36.0f,  0.2f, 52.0f, 1.00f, 0, 0, 0, 4, "normal",      "WARNING",  true,  true,  false, false, false},
        {"TC13", "Rapid Monotonic Surge 230ppm (BLE=1 -> CRIT)",1, 240, 230.0f, 32.0f, 60.0f,  0.5f, 95.0f, 1.00f, 0, 0, 0, 4, "normal",      "CRITICAL", true,  true,  true,  true,  false},
        {"TC14", "Ultra-Slow 15s Leak 212ppm (BLE=0 -> CRIT)",  0, 214, 212.0f, 29.0f,  8.0f,  0.0f, 30.0f, 1.00f, 0, 0, 0, 4, "normal",      "CRITICAL", false, true,  true,  true,  false},
        {"TC15", "Fake YouTube Smoke Alarm (Anti-Spoof->WARN)", 0, 120, 120.0f, 30.0f,  0.0f,  0.0f,  0.0f, 0.00f, 0, 1, 0, 5, "smoke_alarm", "WARNING",  false, true,  false, false, false},
        {"TC16", "Normal Active Cooking (Temp42C, Gas Stable)", 1, 134, 132.0f, 42.0f,  4.0f,  2.2f,  8.0f, 0.25f, 0, 0, 0, 4, "normal",      "SAFE",     true,  false, false, false, false},
        {"TC17", "Joule-Thomson Gas Jet Cooling (195ppm,-2C)",  1, 200, 195.0f, 28.0f, 32.0f, -2.2f, 45.0f, 1.00f, 0, 0, 0, 4, "normal",      "CRITICAL", true,  true,  true,  true,  false},
        {"TC18", "Extreme Pipe Rupture 680ppm (Instant Shield)",1, 680, 125.0f, 30.0f,  5.0f,  0.0f,  5.0f, 0.25f, 0, 0, 0, 4, "normal",      "CRITICAL", true,  true,  true,  true,  false}
    };

    YoloAudioSmoother smoother;
    yolo_smoother_init(&smoother);
    std::vector<int16_t> sim_pcm(YOLO_AUDIO_CLIP_SAMPLES, 0);
    int passed = 0;

    for (const auto& tc : cases) {
        yolo_smoother_init(&smoother);
        int sim_cls = 2; // normal
        if (tc.gpio13_sw_audio_smoke) sim_cls = 0;
        else if (tc.gpio12_sw_audio_gas) sim_cls = 1;

        yolo_fill_sim_waveform(sim_cls, sim_pcm.data());
        float rms = compute_pcm_rms(sim_pcm);
        const char* stable_audio = "normal";
        for (int w = 0; w < tc.sim_frames; ++w) {
            float probs[YOLO_NUM_CLASSES] = {0}, conf = 0.0f;
            yolo_audio_infer_clip_1500ms(sim_pcm.data(), probs, &conf);
            stable_audio = yolo_smoother_update_ex(&smoother, probs, rms, 60.0f);
        }

        SafetySystemInputs sin = {};
        sin.temperature        = tc.temp_c;
        sin.gas_ppm            = tc.raw_gas_ppm;
        sin.ble_present        = (tc.gpio14_sw_ble == 1);
        sin.local_mute_switch  = (tc.gpio17_sw_mute == 1);
        sin.audio_gas_prob     = smoother.ema_probs[1];
        sin.audio_smoke_prob   = smoother.ema_probs[0];
        sin.audio_streak_s     = 0.5f * (float)smoother.consecutive_danger;
        sin.gas_delta_ppm      = tc.d_gas_4s;
        sin.temp_delta_c       = tc.d_temp_4s;
        sin.has_fusion_context = true;
        sin.gas_med3_ppm       = tc.gas_med3_ppm;
        sin.temp_med3_c        = tc.temp_c;
        sin.gas_delta_15s      = tc.d_gas_15s;
        sin.gas_monotonic      = tc.gas_mono;
        sin.gas_baseline_ppm   = 120.0f;
        sin.has_v2_trend       = true;
        std::strncpy(sin.audio_event, stable_audio, sizeof(sin.audio_event) - 1);

        SafetyActuatorOutputs sout = {};
        safety_evaluate_actuators(&sin, &sout);

        bool ok = (std::strcmp(stable_audio, tc.exp_audio) == 0) &&
                  (std::strcmp(sout.status_str, tc.exp_status) == 0) &&
                  (sout.ble_led        == tc.exp_ble_led) &&
                  (sout.fan_state      == tc.exp_fan_relay) &&
                  (sout.buzzer_state   == tc.exp_buzzer) &&
                  (sout.alert_led      == tc.exp_alert_led) &&
                  (sout.spike_filtered == tc.exp_spike_filtered);
        if (ok) passed++;

        std::cout << "[" << tc.id << "] " << (ok ? "PASS" : "FAIL") << " | " << tc.desc << "\n"
                  << "      Inputs : BLE=" << tc.gpio14_sw_ble
                  << " RawGas=" << tc.raw_gas_ppm << " Med3=" << (int)tc.gas_med3_ppm
                  << " d4=" << std::fixed << std::setprecision(1) << tc.d_gas_4s
                  << " d15=" << tc.d_gas_15s << " mono=" << std::setprecision(2) << tc.gas_mono
                  << " Temp=" << std::setprecision(1) << tc.temp_c << "C(dT=" << tc.d_temp_4s << ")"
                  << " MicGas=" << tc.gpio12_sw_audio_gas
                  << " MicSmk=" << tc.gpio13_sw_audio_smoke
                  << " Mute=" << tc.gpio17_sw_mute << "\n"
                  << "      Outputs: status=" << sout.status_str
                  << " reason=" << (sout.reason_str ? sout.reason_str : "none")
                  << " spike_filt=" << (sout.spike_filtered ? "true" : "false")
                  << " (src=" << (sout.shield_triggered ? "SHIELD" : "MLP")
                  << ", mlp=" << SAFETY_STATE_NAMES[sout.mlp_raw_state] << ")"
                  << " | Fan=" << (sout.fan_state ? "ON" : "OFF")
                  << " | Buzzer=" << (sout.buzzer_state ? "ON" : "OFF") << "\n";
    }

    std::cout << "Summary Multimodal Logic v2 Verification: " << passed << "/" << cases.size() << " Test Cases PASSED.\n";
    return passed == (int)cases.size();
}

int main(int argc, char** argv) {
    if (argc >= 3 && std::string(argv[1]) == "--timeline") {
        return run_timeline_csv_replay(argv[2]);
    }
    std::string test_root = (argc >= 2) ? argv[1] : "dataset_tinyml/clean_dataset/test";
    std::string log_path = "dataset_tinyml/esp32s3_virtual_test_log.txt";
    run_test_suite(test_root, log_path);
    run_virtual_node_simulation(test_root);
    bool all_ok = run_wokwi_7_testcase_verification();
    return all_ok ? 0 : 1;
}
