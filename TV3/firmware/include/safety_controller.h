#ifndef SAFETY_CONTROLLER_H
#define SAFETY_CONTROLLER_H

#include <stdint.h>
#include <stdbool.h>
#include <string.h>
#include "yolo_uno_audio_model.h"
#include "safety_fusion_model.h"

#define GAS_DANGER_PPM 300

typedef struct {
    float    temperature;
    uint16_t gas_ppm;
    bool     ble_present;
    bool     tv1_force_fan;
    bool     tv1_mute_buzzer;
    bool     tv2_override_fan;
    bool     tv2_force_fan;
    bool     tv2_mute_buzzer;
    bool     tv2_override_buzzer;
    bool     tv2_force_buzzer;
    bool     local_mute_switch;
    char     audio_event[24];
    float    audio_gas_prob;
    float    audio_smoke_prob;
    float    audio_streak_s;
    float    gas_delta_ppm;
    float    temp_delta_c;
    bool     has_fusion_context;
    // v2 Multi-Horizon Trend & Spike-Filter Context
    float    gas_med3_ppm;
    float    temp_med3_c;
    float    gas_delta_15s;
    float    gas_monotonic;
    float    gas_baseline_ppm;
    bool     has_v2_trend;
} SafetySystemInputs;

typedef struct {
    bool        fan_state;        // GPIO 4/8: MKE-M06 MOSFET SIG (Active-HIGH: HIGH=ON, LOW=OFF -> SUNON 5V Fan)
    bool        buzzer_state;     // GPIO 5/9: MKE-M03 Active Buzzer SIG (Active-HIGH digitalWrite only, NO tone())
    bool        alert_led;        // Logical CRITICAL danger indicator
    bool        ble_led;          // Logical BLE presence indicator
    uint8_t     safety_state;     // 0=SAFE, 1=SUSPECT, 2=WARNING, 3=CRITICAL
    float       state_conf;
    const char* status_str;
    bool        shield_triggered; // true only if Adaptive Simplex HA Safety Shield escalated MLP output
    uint8_t     mlp_raw_state;    // Raw INT8 Fusion MLP prediction before HA Safety Shield check
    const char* reason_str;       // Explainable Edge AI decision reason code
    bool        spike_filtered;   // true if a 1-second transient MQ-2 spike was suppressed by median3
} SafetyActuatorOutputs;

static inline const char* safety_classify_reason(
    uint8_t state,
    float raw_gas,
    float gas_med3,
    float temp_med3,
    bool ble_present,
    float p_gas,
    float p_smk,
    float streak_s,
    float d_gas_4s,
    float d_temp_4s,
    float d_gas_15s,
    float gas_mono,
    float gas_above_base,
    bool spike_filtered
) {
    if (state == SAFETY_STATE_CRITICAL) {
        if (gas_med3 >= 300.0f || raw_gas >= 650.0f) return "hard_limit_gas_300ppm";
        if (temp_med3 >= 55.0f) return "hard_limit_temp_55c";
        if (temp_med3 >= 48.0f && (gas_med3 >= 200.0f || d_temp_4s >= 4.0f || p_smk >= 0.65f)) {
            return "fire_hazard_thermal_gas";
        }
        if (p_smk >= 0.72f && streak_s >= 1.5f) return "cross_verified_smoke_fire";
        if (p_gas >= 0.70f && streak_s >= 1.5f) return "cross_verified_gas_leak";
        if (gas_med3 >= 185.0f && d_gas_4s >= 25.0f && gas_mono >= 0.75f && d_temp_4s <= -1.5f) {
            return "gas_leak_thermal_drop";
        }
        if (gas_med3 >= 220.0f && d_gas_4s >= 45.0f && gas_mono >= 0.75f) {
            return "gas_rapid_surge_early";
        }
        if (!ble_present && gas_med3 >= 205.0f && (d_gas_4s >= 12.0f || d_gas_15s >= 25.0f)) {
            return "unattended_gas_trend";
        }
        return "fusion_critical_confirmed";
    }
    if (state == SAFETY_STATE_WARNING) {
        if ((p_gas >= 0.70f || p_smk >= 0.72f) && streak_s >= 2.0f && gas_med3 < 190.0f && temp_med3 < 46.0f) {
            return "audio_only_unverified";
        }
        if (temp_med3 >= 46.0f) return "high_stove_temp_warning";
        if (gas_med3 < 200.0f && (gas_mono >= 0.75f || gas_above_base >= 55.0f)) {
            return "gas_trend_early_leak";
        }
        return "moderate_gas_ventilation";
    }
    if (state == SAFETY_STATE_SUSPECT) {
        if ((p_gas >= 0.55f || p_smk >= 0.55f) && streak_s >= 0.4f) {
            return "audio_only_suspect";
        }
        return "mild_gas_fluctuation";
    }
    return spike_filtered ? "spike_filtered" : "normal";
}

static inline void safety_evaluate_actuators(
    const SafetySystemInputs* in,
    SafetyActuatorOutputs* out
) {
    float p_gas = in->audio_gas_prob;
    float p_smk = in->audio_smoke_prob;
    float streak_s = in->audio_streak_s;
    float d_gas = in->gas_delta_ppm;
    float d_temp = in->temp_delta_c;

    if (!in->has_fusion_context) {
        if (strcmp(in->audio_event, "gas_hissing") == 0) {
            p_gas = 0.90f;
            p_smk = 0.02f;
            streak_s = 4.0f;
        } else if (strcmp(in->audio_event, "smoke_alarm") == 0) {
            p_gas = 0.02f;
            p_smk = 0.92f;
            streak_s = 2.5f;
        } else {
            p_gas = 0.0f;
            p_smk = 0.0f;
            streak_s = 0.0f;
        }
        d_gas = 0.0f;
        d_temp = 0.0f;
    }

    float raw_gas = (float)in->gas_ppm;
    float temp_med3 = in->temperature;
    float gas_med3 = raw_gas;
    float d_gas_15s = d_gas;
    float gas_mono = (d_gas >= 12.0f) ? 0.75f : 0.0f;
    float gas_base = 120.0f;

    if (in->has_v2_trend) {
        temp_med3 = in->temp_med3_c;
        gas_med3 = in->gas_med3_ppm;
        d_gas_15s = in->gas_delta_15s;
        gas_mono = in->gas_monotonic;
        if (in->gas_baseline_ppm > 10.0f) {
            gas_base = in->gas_baseline_ppm;
        }
    }

    float gas_above_base = (gas_med3 > gas_base) ? (gas_med3 - gas_base) : 0.0f;
    float gas_spike_excess = (raw_gas > gas_med3) ? (raw_gas - gas_med3) : 0.0f;

    float probs[FUSION_NUM_CLASSES] = {0};
    float conf = 1.0f;
    bool shield_triggered = false;
    uint8_t mlp_raw_state = 0;
    uint8_t state = safety_fusion_infer_v2(
        temp_med3,
        gas_med3,
        in->ble_present,
        p_gas,
        p_smk,
        streak_s,
        d_gas,
        d_temp,
        d_gas_15s,
        gas_mono,
        gas_above_base,
        gas_spike_excess,
        probs,
        &conf,
        &shield_triggered,
        &mlp_raw_state
    );

    bool spike_filtered =
        (gas_spike_excess >= 80.0f || (raw_gas >= 240.0f && gas_med3 < 175.0f)) &&
        (state <= SAFETY_STATE_SUSPECT);

    bool muted = in->tv1_mute_buzzer || in->tv2_mute_buzzer || in->local_mute_switch;
    bool want_fan = (state == SAFETY_STATE_WARNING || state == SAFETY_STATE_CRITICAL) || in->tv1_force_fan;
    bool want_buzzer = (state == SAFETY_STATE_CRITICAL) && !muted;

    if (in->tv2_override_fan) {
        want_fan = in->tv2_force_fan;
    }
    if (in->tv2_override_buzzer) {
        want_buzzer = in->tv2_force_buzzer;
    }

    out->fan_state        = want_fan;
    out->buzzer_state     = want_buzzer;
    out->alert_led        = (state == SAFETY_STATE_CRITICAL);
    out->ble_led          = in->ble_present;
    out->safety_state     = state;
    out->state_conf       = conf;
    out->status_str       = (state < FUSION_NUM_CLASSES) ? SAFETY_STATE_NAMES[state] : "SAFE";
    out->shield_triggered = shield_triggered;
    out->mlp_raw_state    = mlp_raw_state;
    out->spike_filtered   = spike_filtered;
    out->reason_str       = safety_classify_reason(
        state, raw_gas, gas_med3, temp_med3, in->ble_present,
        p_gas, p_smk, streak_s, d_gas, d_temp, d_gas_15s,
        gas_mono, gas_above_base, spike_filtered
    );
}

#endif // SAFETY_CONTROLLER_H
