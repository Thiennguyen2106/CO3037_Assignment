#ifndef SAFETY_FUSION_MODEL_H
#define SAFETY_FUSION_MODEL_H

#include <stdint.h>
#include <stdbool.h>
#include <math.h>
#include <stddef.h>

// ============================================================================
// 5-Sensor Multimodal Safety Fusion TinyML v2 (ESP32-S3 / Yolo:UNO)
// Architecture: Adaptive Simplex / Runtime Assurance (ML-First + Life-Safety Shield)
//   - High-Performance (HP) Primary Controller: REAL INT8 Quantized MLP 12 -> 32 -> 16 -> 4
//   - High-Assurance (HA) Safety Shield       : Strictly one-way escalate-only guardrails
//                                               with 3s median spike immunity & full audio anti-spoof
// Inputs (12-D): [temp_med3, gas_med3, ble_present, audio_gas_prob,
//                 audio_smoke_prob, audio_streak_s, gas_delta_4s, temp_delta_4s,
//                 gas_delta_15s, gas_mono, gas_above_base, gas_spike_excess]
// Output       : 0 = SAFE, 1 = SUSPECT, 2 = WARNING, 3 = CRITICAL
// Pure MLP Acc : FP32=98.09% | INT8=98.12%
// With Shield  : 98.91% (Shield Intervention Rate: 0.78%)
// ============================================================================

#define FUSION_MODEL_VERSION       2
#define FUSION_NUM_FEATURES        12
#define FUSION_HIDDEN1             32
#define FUSION_HIDDEN2             16
#define FUSION_NUM_CLASSES         4
#define FUSION_PARAM_COUNT         1012
#define FUSION_QUANTIZED_INT8      1
#define FUSION_MODEL_INT8_BYTES    1168
#define FUSION_MODEL_INT8_TOTAL    1380
#define FUSION_INPUT_INV_SCALE     18.5682278f

typedef enum {
    SAFETY_STATE_SAFE     = 0,
    SAFETY_STATE_SUSPECT  = 1,
    SAFETY_STATE_WARNING  = 2,
    SAFETY_STATE_CRITICAL = 3
} SafetyFusionState;

static const char* SAFETY_STATE_NAMES[FUSION_NUM_CLASSES] = {
    "SAFE",
    "SUSPECT",
    "WARNING",
    "CRITICAL"
};

static const float FUSION_FEAT_MEAN[FUSION_NUM_FEATURES] = {
    35.5537224f, 190.8958435f, 0.6016406f, 0.3716122f, 0.2450158f, 0.9533468f,
    26.2981720f, 0.7726349f, 41.7820587f, 0.4941211f, 71.9016876f, 38.5329132f
};

static const float FUSION_FEAT_STD[FUSION_NUM_FEATURES] = {
    8.5199614f, 77.0420837f, 0.4895714f, 0.2721340f, 0.2394537f, 1.5425340f,
    41.8817978f, 3.0336125f, 63.7414398f, 0.3847986f, 75.7170792f, 100.7345200f
};

static const int8_t FUSION_W1_Q[FUSION_NUM_FEATURES * FUSION_HIDDEN1] = {
     -64,  -34,  -20,    6,   57,  -33,   23,   -6,  -28,  114,  -84,  -25,   12, -125,   17,   56,
      58,    3,  -33, -127,  -14,   27,   22,    0,   31,  127,  -41,  127,   -9,    0,  -26,  -77,
      28,  -39,  -42,  -12,  -80,  -55,  -24,  -70,   12,  -21,  -45,  127,  -61,   81,  127,  -46,
     127,  127,  127,  -98,  -32, -127,  -33,  127,  -11,  -31,   57,   67,  -72,  127,    3,   24,
     -76,   -5,   -7,   21,    8,   -4,  -67,  -60,   69,   43,   32,   -5,  -31,  117,  -48,   35,
      85,  -15,  -52,   33,    4,  -49,  -16,   -2,  -44,   -1,   34, -100,  -11,  -19,    6,   32,
     -23,   50,  -81,   -6,  -33,  -81,  -25,   52,   38,   59,   -8,   63,  -93,  102,  -48,  -27,
     -66,  -12,  -92,   79,    2,   14,  127,   -7,   82,   -7,  -94,   68,    5,   91,   -9,   17,
     -23,   47,  -24,    5,   41,  -46,    9,   44,    3,   52,  -37,  -67,  -46,  -21,  112,    2,
     -62,  -12,   89,   61,   -4,   15,  -51,   -1,   50,   -5,  121,   16,    7, -109,   -9,   19,
     127,  127,    7, -127,  127,   -8,   39,   54,  -46,  127,  -64,   39,  -63,   36,  -29,  -77,
      81,  -23,   31,   25,  127,   80,  -26,  -29,  -36,   -1,   43,   77, -127,   26,  -20, -127,
      34,   29,   33,  -93,  -26,   24, -112,  127, -127,  127,  -44,  -23,  111,  -48,   59,  127,
      -8,   -5,   80,   24,  -18,  -20,   -6,   10, -127,    1,   74,   -2,    9,  -19, -118,   -6,
      12,   14,  -38,  -91,   75,  -65,  -17,   43,   48,    8,   79,  -67,  127,   12,   70,  105,
      23,   33,   35,    2,  -34,   11,   -4,   -1,  -10,   -1, -127,   50,  -21,   17,    4,    2,
       4,    3,   54,  -86,  -29, -127, -127,   79,  -79,  -54,  -17,    8,  -87,   65,  -53,   97,
     -17,   -4,   13,   10,   18,  -66,  -27,    3,   28,   -7,  -70,   37,    2,   23, -127,   -4,
      44,   12,  127,  -54,  -30,   26,  -31,  -50,   -8,   70,  127,  -27,  -92,  -82,    3,   61,
       1,  -18,   10,   -3,    7,   58,   39,    2,    1,   -1,  -20,  -24,   -3,  106,   53,   24,
      40,    0,  -24,   43,  -75,  -76,  -27,  -21,   19,   62,    8,   32,    6, -127,   25,   96,
      30,   48,   38,  -86,  -42,  -55,  -18,   17,  -37,   -6,  -76,   69,  -20,   88,  -25,   96,
     -45,   47,   32,   50,  -14,    8,  -44,  -49,    1,  -57,  -27,   49,   -9,  -97,   73,  -41,
      -6,    1,    0,  -36,   -9,   24,  -18,  -11,   24,  -15,   22,  -22,   -1,  -42,   26,  -19
};
static const int32_t FUSION_B1_Q[FUSION_HIDDEN1] = {
    1103, -1719, 868, -2627, -1324, 1199, -1882, 1337,
    299, -1585, -1869, 2013, -713, 2048, -2133, 197,
    782, -226, 3396, -2636, -1845, -1229, -1865, 1208,
    27, -2256, 2522, -3297, 713, -890, -548, 591
};
static const float FUSION_M1_REQ[FUSION_HIDDEN1] = {
    0.0051543f, 0.0042593f, 0.0058172f, 0.0039959f, 0.0049426f, 0.0032636f, 0.0049200f, 0.0039319f,
    0.0039529f, 0.0025891f, 0.0033994f, 0.0051162f, 0.0034099f, 0.0025547f, 0.0035638f, 0.0038113f,
    0.0037820f, 0.0073893f, 0.0048304f, 0.0036896f, 0.0097972f, 0.0051476f, 0.0054135f, 0.0132656f,
    0.0043438f, 0.0139962f, 0.0038274f, 0.0036128f, 0.0115119f, 0.0032524f, 0.0045645f, 0.0047403f
};

static const int8_t FUSION_W2_Q[FUSION_HIDDEN1 * FUSION_HIDDEN2] = {
       1,   99,  -30,   66,   28,  -38,  -38, -101,    0,   -9, -127,  -35,   82,  -13,   -3, -109,
      45,   19,   22,    9,   54,   19,   -6,   21,    0,  -21,  -98,   44,    2,  -13,    4,  -63,
      -3,  -29,  127,  120,  -67,   54,  -14,  -82,    0,  -14,  -47,   89,   12,   22,   24,   -4,
     -17,   69,   62,   39,    0,   29,  -62,  -30,    0,   -3,  -59,   36,   12,   59,   60,  -22,
     -15,  -85,  113,   29,  -78,   51,    7,  -32,    0,  -35,  -77,   94,  -17,  -33,   31,  -51,
     -13,  127,   -5,  -37,  -11,   -3,   34,   38,    0,   23,   64,  -38,   78,   13,    0,   35,
      -3,   12,  -22,  -61,  -34,  -34,   36,  111,    0,  -23,   27,  -54,  115,   34,  -30,   -4,
     -43,  -35,  -26,  -47,   25,    9,  -40,  -57,    0,   25,   50,  -42,  -82,  -52,  -48,   -4,
     -36,   23,   93,  -88,  -31,  -17,  -18,   22,    0,   37,   72,   -4,   75,   17,  -28,   10,
      23,  -26,   54,   -9,   28,   21,  -33,  -61,    0,   14,  -54,  -16, -113,  -11,   36,  -22,
     -13,    0,   26,  -84,  -45,  -33,   23,    4,    0,    6,   91,  -56,   54,   12,  -17,  -14,
      37,   63, -117,   90,    5,   77,  -17,   60,    0,  -21,  -26,   69,  -30,  -47,   34,  -35,
     -28,   23,   21,   38,   10,   -2,  -77,   42,    0,   37,  -33,  -73,   44,   15,   50,  -66,
      37,  -39,  -63,    1,   31,   25,   11,   33,    0,   41,   12,   17,   51,  -50,  -51,   40,
       6,   -5,   10,  120,    0,   38,  -25,  -74,    0,   14,  -13,   62,  -60,  -21,   13,   -2,
      -7,  -17,   70, -117,  -24,  127,   -5,  -37,    0,   -7,   11,  -48,  -67,   46,   67,  -54,
      19,  -33,  -66,  -96,    0,  -17,   46,  -14,    0,   49,  -49,  -28,   74,  -25,  -35,   11,
      44,    2,  -34,  106,    2,    4,    8,   55,    0,  -57,  -76,  108,   48,   -2,   82,  -78,
      -8,   -8,  -61,    8, -127,  -48,   87,   26,    0,  -12,   70,   57,  -29,   -3,  -17,  -43,
      52,   31,   -1, -102,   40,   74,  -18,   73,    0,    1,    1,   12,   44,  -28,    4,   25,
     -40,   17,   23,  113,  -25,  -13,  -27,   94,    0, -108,  -19,  -58,   96,    0,  -26, -119,
       2,   18,   94,   26,   59,   -9,  -25,   33,    0,  -11,   51,   42,   20,  -87,  -34,   16,
      63,  -15,  -39,   -6,   26,  -73,   16,   50,    0,    0,   82,  -32, -127,   -6,  -44,   66,
      96,  -91, -107,  -23,  -39,   14,  127,  107,    0,  -74,   21,  127,  -33,  -94,   30,  -24,
       2,  -19,  -60,  -69,  -60,   30,   -5,   82,    0,   24,    6,   42,  -57,    4,   53,   59,
     127,  -28,  -58,  -52,  -43,   46,   83, -112,    0, -127, -102,   51,   51,  -44,   93, -127,
     -71,   47,  -34,   22,  -77,   18,  -11,   57,    0,   29,    1,   78,  -39,  -45,   15,   67,
      49,  -27,  -58, -127,    3,   92,   35,    7,    0,  -27,   16,    9,  -16,    7,   71,   -4,
      28,   66,   11,  -23,  -92,   62,  -13, -127,    0,   46,  115,  -43,  -38,  127,  127,   60,
      69,  -19,   12,   37,   52,    7,  -24,  -11,    0,    6,  -62,   76,  -42,   21,   33,    6,
     -39,   61,    0,  -11,   -3,   -6,  -44,   22,    0,   76,   14,    3,   -4,  -12,    3,   83,
      28,   26,   86,   45,  -59,    0,   22,   42,    0,  -47,   53,    8,  -68,   45,   46,  -33
};
static const int32_t FUSION_B2_Q[FUSION_HIDDEN2] = {
    51452, 26239, 6985, -11275, -55121, 60658, 7527, 28815,
    -183465552, -20457, -10121, 60347, 6468, -21193, 66428, -49698
};
static const float FUSION_M2_REQ[FUSION_HIDDEN2] = {
    0.0036253f, 0.0015873f, 0.0020696f, 0.0021074f, 0.0037132f, 0.0031297f, 0.0042601f, 0.0037264f,
    0.0000000f, 0.0059131f, 0.0024044f, 0.0038210f, 0.0020100f, 0.0060893f, 0.0023152f, 0.0017012f
};

static const int8_t FUSION_W3_Q[FUSION_HIDDEN2 * FUSION_NUM_CLASSES] = {
     -95,  -31,   31,   64,   50,  -32,   -4,   -3,   79,  -50,   15,  -32,    6,   32,  -71,   47,
      -3,  -67,  -24,  102,    6,  -30,  -42,   77, -127,   12,   60,   19,  -27,  -48,  117,  -70,
       0,    0,    0,    0,   59,   83, -127,   15,   -4,   57,   18,  -80,  -16,  -59,  -40,  127,
      31,    8,   32,  -74,  118, -127,   65,  -43,   13,  -42,  -15,   56,    9,   40,  -40,   -1
};
static const int32_t FUSION_B3_Q[FUSION_NUM_CLASSES] = {
    12774, -31699, -3252, 25217
};
static const float FUSION_M3_DEQ[FUSION_NUM_CLASSES] = {
    0.0021042f, 0.0026730f, 0.0030839f, 0.0025494f
};

static inline uint8_t safety_fusion_infer_v2(
    float temp_med3,
    float gas_med3,
    bool ble_present,
    float audio_gas_prob,
    float audio_smoke_prob,
    float audio_streak_s,
    float gas_delta_4s,
    float temp_delta_4s,
    float gas_delta_15s,
    float gas_mono,
    float gas_above_base,
    float gas_spike_excess,
    float probs_out[FUSION_NUM_CLASSES],
    float* conf_out,
    bool* shield_triggered_out,
    uint8_t* mlp_raw_cls_out
) {
    if (gas_above_base < 0.0f) gas_above_base = 0.0f;
    if (gas_spike_excess < 0.0f) gas_spike_excess = 0.0f;
    if (gas_mono < 0.0f) gas_mono = 0.0f;
    if (gas_mono > 1.0f) gas_mono = 1.0f;

    float raw[FUSION_NUM_FEATURES] = {
        temp_med3,
        gas_med3,
        ble_present ? 1.0f : 0.0f,
        audio_gas_prob,
        audio_smoke_prob,
        audio_streak_s,
        gas_delta_4s,
        temp_delta_4s,
        gas_delta_15s,
        gas_mono,
        gas_above_base,
        gas_spike_excess
    };

    // 1) High-Performance (HP) Primary Controller: REAL INT8 Quantized Fusion MLP (12->32->16->4)
    int8_t x_q[FUSION_NUM_FEATURES];
    for (int i = 0; i < FUSION_NUM_FEATURES; ++i) {
        float xn = (raw[i] - FUSION_FEAT_MEAN[i]) / FUSION_FEAT_STD[i];
        int32_t q = (int32_t)lroundf(xn * FUSION_INPUT_INV_SCALE);
        if (q > 127) q = 127;
        if (q < -127) q = -127;
        x_q[i] = (int8_t)q;
    }

    int8_t h1_q[FUSION_HIDDEN1];
    for (int j = 0; j < FUSION_HIDDEN1; ++j) {
        int32_t acc = FUSION_B1_Q[j];
        for (int i = 0; i < FUSION_NUM_FEATURES; ++i) {
            acc += (int32_t)x_q[i] * (int32_t)FUSION_W1_Q[i * FUSION_HIDDEN1 + j];
        }
        if (acc <= 0) {
            h1_q[j] = -128;
        } else {
            int32_t q = (int32_t)lroundf((float)acc * FUSION_M1_REQ[j]) - 128;
            if (q > 127) q = 127;
            h1_q[j] = (int8_t)q;
        }
    }

    int8_t h2_q[FUSION_HIDDEN2];
    for (int j = 0; j < FUSION_HIDDEN2; ++j) {
        int32_t acc = FUSION_B2_Q[j];
        for (int i = 0; i < FUSION_HIDDEN1; ++i) {
            acc += (int32_t)h1_q[i] * (int32_t)FUSION_W2_Q[i * FUSION_HIDDEN2 + j];
        }
        if (acc <= 0) {
            h2_q[j] = -128;
        } else {
            int32_t q = (int32_t)lroundf((float)acc * FUSION_M2_REQ[j]) - 128;
            if (q > 127) q = 127;
            h2_q[j] = (int8_t)q;
        }
    }

    float logits[FUSION_NUM_CLASSES];
    float max_l = -1e9f;
    for (int j = 0; j < FUSION_NUM_CLASSES; ++j) {
        int32_t acc = FUSION_B3_Q[j];
        for (int i = 0; i < FUSION_HIDDEN2; ++i) {
            acc += (int32_t)h2_q[i] * (int32_t)FUSION_W3_Q[i * FUSION_NUM_CLASSES + j];
        }
        float l = (float)acc * FUSION_M3_DEQ[j];
        logits[j] = l;
        if (l > max_l) max_l = l;
    }

    float p_local[FUSION_NUM_CLASSES];
    float exp_sum = 0.0f;
    for (int j = 0; j < FUSION_NUM_CLASSES; ++j) {
        p_local[j] = expf(logits[j] - max_l);
        exp_sum += p_local[j];
    }
    uint8_t mlp_cls = 0;
    for (int j = 0; j < FUSION_NUM_CLASSES; ++j) {
        p_local[j] /= exp_sum;
        if (p_local[j] > p_local[mlp_cls]) mlp_cls = (uint8_t)j;
    }

    // 2) High-Assurance (HA) Adaptive Simplex Life-Safety Shield (Escalate-Only)
    //    - 3s median spike immunity (1s transient puffs < 650 ppm are filtered)
    //    - Full audio anti-spoof (gas_hissing & smoke_alarm need physical corroboration for CRITICAL)
    float raw_gas_est = gas_med3 + gas_spike_excess;
    bool ha_critical =
        (gas_med3 >= 300.0f) ||
        (raw_gas_est >= 650.0f) ||
        (temp_med3 >= 55.0f) ||
        (temp_med3 >= 48.0f && (gas_med3 >= 200.0f || temp_delta_4s >= 4.0f || audio_smoke_prob >= 0.65f)) ||
        (audio_smoke_prob >= 0.72f && audio_streak_s >= 1.5f &&
            (temp_med3 >= 40.0f || temp_delta_4s >= 2.0f || gas_med3 >= 175.0f || gas_delta_4s >= 15.0f || gas_above_base >= 45.0f)) ||
        (audio_gas_prob >= 0.70f && audio_streak_s >= 1.5f &&
            (gas_med3 >= 175.0f || gas_delta_4s >= 15.0f || gas_above_base >= 40.0f)) ||
        (!ble_present && audio_gas_prob >= 0.70f && audio_streak_s >= 1.5f &&
            (gas_med3 >= 160.0f || gas_delta_4s >= 12.0f || gas_above_base >= 30.0f)) ||
        (gas_med3 >= 220.0f && gas_delta_4s >= 45.0f && gas_mono >= 0.75f) ||
        (!ble_present && gas_med3 >= 205.0f && gas_mono >= 0.75f && (gas_delta_4s >= 12.0f || gas_delta_15s >= 25.0f)) ||
        (!ble_present && gas_med3 >= 220.0f && gas_delta_4s >= 15.0f) ||
        (gas_med3 >= 185.0f && gas_delta_4s >= 25.0f && gas_mono >= 0.75f && temp_delta_4s <= -1.5f);

    bool ha_min_vent =
        (gas_med3 >= 200.0f) ||
        (!ble_present && gas_med3 >= 190.0f) ||
        (gas_med3 >= 165.0f && gas_mono >= 0.75f && (gas_delta_4s >= 20.0f || gas_delta_15s >= 30.0f));

    uint8_t best_cls = mlp_cls;
    bool shield_triggered = false;
    if (ha_critical && best_cls < SAFETY_STATE_CRITICAL) {
        best_cls = SAFETY_STATE_CRITICAL;
        shield_triggered = true;
    } else if (ha_min_vent && best_cls < SAFETY_STATE_WARNING) {
        best_cls = SAFETY_STATE_WARNING;
        shield_triggered = true;
    }

    if (probs_out != NULL) {
        for (int j = 0; j < FUSION_NUM_CLASSES; ++j) probs_out[j] = p_local[j];
    }
    if (conf_out != NULL) {
        *conf_out = shield_triggered ? 1.0f : p_local[best_cls];
    }
    if (shield_triggered_out != NULL) {
        *shield_triggered_out = shield_triggered;
    }
    if (mlp_raw_cls_out != NULL) {
        *mlp_raw_cls_out = mlp_cls;
    }
    return best_cls;
}

// Backward-compatible 8-feature wrapper (derives default v2 features cleanly)
static inline uint8_t safety_fusion_infer_ex(
    float temp_c,
    float gas_ppm,
    bool ble_present,
    float audio_gas_prob,
    float audio_smoke_prob,
    float audio_streak_s,
    float gas_delta_ppm,
    float temp_delta_c,
    float probs_out[FUSION_NUM_CLASSES],
    float* conf_out,
    bool* shield_triggered_out,
    uint8_t* mlp_raw_cls_out
) {
    float gas_above = (gas_ppm > 120.0f) ? (gas_ppm - 120.0f) : 0.0f;
    float mono_est = (gas_delta_ppm >= 12.0f) ? 0.75f : 0.0f;
    return safety_fusion_infer_v2(
        temp_c, gas_ppm, ble_present,
        audio_gas_prob, audio_smoke_prob, audio_streak_s,
        gas_delta_ppm, temp_delta_c,
        gas_delta_ppm, mono_est, gas_above, 0.0f,
        probs_out, conf_out, shield_triggered_out, mlp_raw_cls_out
    );
}

static inline uint8_t safety_fusion_infer(
    float temp_c,
    float gas_ppm,
    bool ble_present,
    float audio_gas_prob,
    float audio_smoke_prob,
    float audio_streak_s,
    float gas_delta_ppm,
    float temp_delta_c,
    float probs_out[FUSION_NUM_CLASSES],
    float* conf_out
) {
    return safety_fusion_infer_ex(
        temp_c, gas_ppm, ble_present,
        audio_gas_prob, audio_smoke_prob, audio_streak_s,
        gas_delta_ppm, temp_delta_c,
        probs_out, conf_out, NULL, NULL
    );
}

#endif // SAFETY_FUSION_MODEL_H
