#include "sensor_manager.h"
#include "config.h"
#include <math.h>

namespace {

// ============================================================================
// BỘ LỌC TRUNG BÌNH TRƯỢT (MOVING AVERAGE) CHO CẢM BIẾN GAS MQ (GPIO4 - ADC1)
// ============================================================================
uint16_t s_mqBuffer[MQ_MA_WINDOW] = {0};
uint8_t s_mqIndex = 0;
uint8_t s_mqCount = 0;
uint32_t s_mqSum = 0;
uint32_t s_lastMqSampleMs = 0;

// ============================================================================
// MÁY TRẠNG THÁI NON-BLOCKING CHO MODBUS RTU RS485 (PTA9B01 + HW-0519)
// ============================================================================
enum class ModbusBusState : uint8_t {
    IDLE = 0,
    WAITING_RESPONSE,
    SCAN_WAITING
};

const uint32_t kScanBaudList[] = {9600, 4800, 2400, 19200};
constexpr uint8_t kScanBaudCount = sizeof(kScanBaudList) / sizeof(kScanBaudList[0]);

ModbusBusState s_mbState = ModbusBusState::IDLE;
uint8_t s_activeSlaveId = MODBUS_SLAVE_ID;
uint32_t s_activeBaud = RS485_BAUD;
uint32_t s_consecutiveErrs = 0;
uint8_t s_scanBaudIdx = 0;

uint32_t s_lastModbusPollMs = 0;
uint32_t s_modbusReqSentMs = 0;
uint8_t s_rxBuf[16];
uint8_t s_rxLen = 0;

// Tính mã kiểm tra lỗi CRC-16 chuẩn công nghiệp Modbus RTU (Polynomial 0xA001)
uint16_t calcModbusCRC16(const uint8_t *buf, size_t len) {
    uint16_t crc = 0xFFFF;
    for (size_t i = 0; i < len; ++i) {
        crc ^= static_cast<uint16_t>(buf[i]);
        for (uint8_t bit = 0; bit < 8; ++bit) {
            if (crc & 0x0001) {
                crc = (crc >> 1) ^ 0xA001;
            } else {
                crc >>= 1;
            }
        }
    }
    return crc;
}

void configureModbusUart(uint32_t baud) {
    Serial2.end();
    Serial2.begin(baud, SERIAL_8N1, RS485_RX_PIN, RS485_TX_PIN);
}

// Gửi khung hỏi Modbus Function 0x03 qua module tự động đảo chiều HW-0519
void sendModbusReadFrame(uint8_t slaveId, uint16_t startReg, uint16_t regCount) {
    while (Serial2.available() > 0) {
        Serial2.read();
    }
    s_rxLen = 0;

    uint8_t frame[8];
    frame[0] = slaveId;
    frame[1] = MODBUS_FUNC_CODE;
    frame[2] = static_cast<uint8_t>((startReg >> 8) & 0xFF);
    frame[3] = static_cast<uint8_t>(startReg & 0xFF);
    frame[4] = static_cast<uint8_t>((regCount >> 8) & 0xFF);
    frame[5] = static_cast<uint8_t>(regCount & 0xFF);

    const uint16_t crc = calcModbusCRC16(frame, 6);
    frame[6] = static_cast<uint8_t>(crc & 0xFF);        // CRC Low byte trước
    frame[7] = static_cast<uint8_t>((crc >> 8) & 0xFF); // CRC High byte sau

    Serial2.write(frame, sizeof(frame));
}

// Quy đổi điện áp thực tại chân AO cảm biến MQ (V) sang nồng độ khí gas (ppm)
// Đồng bộ theo công thức đã kiểm chứng thực tế trên phần cứng ESP32-S3
uint16_t convertGasVoltageToPpm(float sensorVoltage) {
    if (sensorVoltage <= MQ_CLEAN_AIR_V) {
        return 50;
    }

    float ppm = 50.0f + (sensorVoltage - MQ_CLEAN_AIR_V) * (950.0f / (4.5f - MQ_CLEAN_AIR_V));
    if (ppm > static_cast<float>(MQ_MAX_PPM)) {
        ppm = static_cast<float>(MQ_MAX_PPM);
    }
    return static_cast<uint16_t>(ppm + 0.5f);
}

void startNonBlockingScanStep(uint32_t nowMs) {
    const uint32_t testBaud = kScanBaudList[s_scanBaudIdx];
    configureModbusUart(testBaud);
    sendModbusReadFrame(MODBUS_BROADCAST_ID, PTA9B01_REG_STATION_ID, 1);
    s_modbusReqSentMs = nowMs;
    s_mbState = ModbusBusState::SCAN_WAITING;
}

void updateModbusHardware(SystemState &state, uint32_t nowMs) {
    // 1. Trạng thái rảnh: định kỳ gửi lệnh đọc đồng thời Nhiệt độ (0x0000) & Điện trở PT100 (0x0001)
    if (s_mbState == ModbusBusState::IDLE) {
        if (nowMs - s_lastModbusPollMs >= MODBUS_POLL_MS) {
            s_lastModbusPollMs = nowMs;
            sendModbusReadFrame(s_activeSlaveId, PTA9B01_REG_TEMP, 2);
            s_modbusReqSentMs = nowMs;
            s_mbState = ModbusBusState::WAITING_RESPONSE;
        }
        return;
    }

    // Thu thập các byte phản hồi từ Serial2 mà không chặn vòng lặp chính
    while (Serial2.available() > 0 && s_rxLen < sizeof(s_rxBuf)) {
        s_rxBuf[s_rxLen++] = static_cast<uint8_t>(Serial2.read());
    }

    // 2. Trạng thái đang quét tự động non-blocking (khi mất kết nối kéo dài hoặc cắm nóng PTA9B01)
    if (s_mbState == ModbusBusState::SCAN_WAITING) {
        if (s_rxLen >= 7) {
            const uint16_t rxCrc = static_cast<uint16_t>(s_rxBuf[5]) |
                                   (static_cast<uint16_t>(s_rxBuf[6]) << 8);
            const uint16_t calcCrc = calcModbusCRC16(s_rxBuf, 5);
            if (s_rxBuf[1] == MODBUS_FUNC_CODE && s_rxBuf[2] == 0x02 && rxCrc == calcCrc) {
                s_activeBaud = kScanBaudList[s_scanBaudIdx];
                s_activeSlaveId = static_cast<uint8_t>(
                    (static_cast<uint16_t>(s_rxBuf[3]) << 8) | static_cast<uint16_t>(s_rxBuf[4])
                );
                state.modbus_baud = s_activeBaud;
                state.modbus_slave_id = s_activeSlaveId;
                s_consecutiveErrs = 0;
                s_mbState = ModbusBusState::IDLE;
                Serial.printf("[MODBUS] Auto-scan phat hien PTA9B01! Baud: %lu bps | Slave ID: 0x%02X\n",
                              static_cast<unsigned long>(s_activeBaud), s_activeSlaveId);
                return;
            }
        }

        if (nowMs - s_modbusReqSentMs >= 200) {
            s_scanBaudIdx++;
            if (s_scanBaudIdx < kScanBaudCount) {
                startNonBlockingScanStep(nowMs);
            } else {
                // Quét hết danh sách chưa thấy -> quay về cấu hình mặc định 9600 bps, ID 0x01
                s_activeBaud = RS485_BAUD;
                s_activeSlaveId = MODBUS_SLAVE_ID;
                state.modbus_baud = s_activeBaud;
                state.modbus_slave_id = s_activeSlaveId;
                configureModbusUart(s_activeBaud);
                s_consecutiveErrs = 0;
                s_lastModbusPollMs = nowMs;
                s_mbState = ModbusBusState::IDLE;
            }
        }
        return;
    }

    // 3. Trạng thái chờ phản hồi 2 thanh ghi từ PTA9B01 (9 bytes):
    // [SlaveID][0x03][ByteCount=4][TempHi][TempLo][ResHi][ResLo][CRCLo][CRCHi]
    if (s_rxLen >= 9) {
        const uint16_t rxCrc = static_cast<uint16_t>(s_rxBuf[7]) |
                               (static_cast<uint16_t>(s_rxBuf[8]) << 8);
        const uint16_t expectedCrc = calcModbusCRC16(s_rxBuf, 7);

        if (s_rxBuf[0] == s_activeSlaveId &&
            s_rxBuf[1] == MODBUS_FUNC_CODE &&
            s_rxBuf[2] == 0x04 &&
            rxCrc == expectedCrc) {
            const int16_t rawTemp = static_cast<int16_t>(
                (static_cast<uint16_t>(s_rxBuf[3]) << 8) | static_cast<uint16_t>(s_rxBuf[4])
            );
            const uint16_t rawRes =
                (static_cast<uint16_t>(s_rxBuf[5]) << 8) | static_cast<uint16_t>(s_rxBuf[6]);

            const float tempC = static_cast<float>(rawTemp) * MODBUS_TEMP_SCALE;
            const float resOhm = static_cast<float>(rawRes) * 0.1f;

            if (tempC >= -50.0f && tempC <= 300.0f) {
                state.temperature = tempC;
                state.pt100_ohm = resOhm;
                state.temp_valid = true;
                state.modbus_ok_count++;
                s_consecutiveErrs = 0;
            } else {
                state.modbus_err_count++;
                s_consecutiveErrs++;
            }
        } else {
            state.modbus_err_count++;
            s_consecutiveErrs++;
        }
        s_mbState = ModbusBusState::IDLE;
        return;
    }

    // Hết thời gian chờ phản hồi -> ghi nhận lỗi nhưng không chặn hệ thống
    if (nowMs - s_modbusReqSentMs >= MODBUS_TIMEOUT_MS) {
        state.modbus_err_count++;
        s_consecutiveErrs++;

        if (s_consecutiveErrs >= 5) {
            state.temp_valid = false;
        }

        // Sau 10 lần lỗi liên tiếp (~5s), tự động kích hoạt chu trình dò lại Baud/ID non-blocking
        if (s_consecutiveErrs >= 10) {
            s_scanBaudIdx = 0;
            startNonBlockingScanStep(nowMs);
        } else {
            s_mbState = ModbusBusState::IDLE;
        }
    }
}

void updateMqHardware(SystemState &state, uint32_t nowMs) {
    if (nowMs - s_lastMqSampleMs < MQ_SAMPLE_MS) {
        return;
    }
    s_lastMqSampleMs = nowMs;

    // Đọc điện áp chuẩn hóa bằng hiệu chuẩn eFuse trên chân GPIO4 (ADC1_CH3 của ESP32-S3)
    const uint16_t sampleMv = static_cast<uint16_t>(analogReadMilliVolts(MQ_ADC_PIN));

    s_mqSum -= s_mqBuffer[s_mqIndex];
    s_mqBuffer[s_mqIndex] = sampleMv;
    s_mqSum += sampleMv;

    s_mqIndex = (s_mqIndex + 1) % MQ_MA_WINDOW;
    if (s_mqCount < MQ_MA_WINDOW) {
        s_mqCount++;
    }

    const float avgPinMv = static_cast<float>(s_mqSum) / static_cast<float>(s_mqCount);
    const float sensorAoMv = avgPinMv * MQ_VOLTAGE_DIVIDER;

    state.mq_mv = static_cast<uint16_t>(avgPinMv + 0.5f);
    state.mq_ao_mv = static_cast<uint16_t>(sensorAoMv + 0.5f);
    state.gas_ppm = convertGasVoltageToPpm(sensorAoMv / 1000.0f);
}

void updateMockSensors(SystemState &state, uint32_t nowMs) {
    if (nowMs - s_lastMqSampleMs < 250) {
        return;
    }
    s_lastMqSampleMs = nowMs;

    const float phase = static_cast<float>(nowMs % 20000UL) / 20000.0f * 6.2831853f;
    if (state.mock_alarm_test) {
        // Kịch bản giả lập sự cố rò rỉ khí gas vượt ngưỡng 300 ppm & nhiệt bếp tăng cao
        state.temperature = 52.4f + 1.8f * sinf(phase);
        state.pt100_ohm = 100.0f + 0.385f * state.temperature;
        state.gas_ppm = static_cast<uint16_t>(430.0f + 45.0f * sinf(phase * 2.0f));
        state.mq_mv = 1480;
        state.mq_ao_mv = static_cast<uint16_t>(1480.0f * MQ_VOLTAGE_DIVIDER);
    } else {
        // Kịch bản bếp sinh hoạt ổn định bình thường
        state.temperature = 32.8f + 1.1f * sinf(phase);
        state.pt100_ohm = 100.0f + 0.385f * state.temperature;
        state.gas_ppm = static_cast<uint16_t>(75.0f + 12.0f * sinf(phase * 1.5f));
        state.mq_mv = 430;
        state.mq_ao_mv = static_cast<uint16_t>(430.0f * MQ_VOLTAGE_DIVIDER);
    }
    state.temp_valid = true;
}

} // namespace

bool sensorAutoDetectModbus(SystemState &state) {
    Serial.println(F("[MODBUS] Dang tu dong do Baud rate va Slave ID cua PTA9B01..."));

    for (uint8_t idx = 0; idx < kScanBaudCount; ++idx) {
        const uint32_t baud = kScanBaudList[idx];
        configureModbusUart(baud);
        delay(30);

        sendModbusReadFrame(MODBUS_BROADCAST_ID, PTA9B01_REG_STATION_ID, 1);
        Serial2.flush();

        uint8_t rx[16] = {0};
        uint8_t len = 0;
        const uint32_t startMs = millis();
        while ((millis() - startMs < 200) && (len < 7)) {
            if (Serial2.available() > 0) {
                rx[len++] = static_cast<uint8_t>(Serial2.read());
            }
        }

        if (len == 7 && rx[1] == MODBUS_FUNC_CODE && rx[2] == 0x02) {
            const uint16_t rxCrc = static_cast<uint16_t>(rx[5]) |
                                   (static_cast<uint16_t>(rx[6]) << 8);
            const uint16_t calcCrc = calcModbusCRC16(rx, 5);
            if (rxCrc == calcCrc) {
                s_activeBaud = baud;
                s_activeSlaveId = static_cast<uint8_t>(
                    (static_cast<uint16_t>(rx[3]) << 8) | static_cast<uint16_t>(rx[4])
                );
                state.modbus_baud = s_activeBaud;
                state.modbus_slave_id = s_activeSlaveId;
                s_consecutiveErrs = 0;
                s_mbState = ModbusBusState::IDLE;
                Serial.printf("[MODBUS] Da phat hien PTA9B01! Baud: %lu bps | Slave ID: 0x%02X (%u)\n",
                              static_cast<unsigned long>(s_activeBaud),
                              s_activeSlaveId,
                              s_activeSlaveId);
                return true;
            }
        }
    }

    s_activeBaud = RS485_BAUD;
    s_activeSlaveId = MODBUS_SLAVE_ID;
    state.modbus_baud = s_activeBaud;
    state.modbus_slave_id = s_activeSlaveId;
    configureModbusUart(s_activeBaud);
    delay(30);
    s_mbState = ModbusBusState::IDLE;
    Serial.println(F("[MODBUS] Chua phan hoi khi quet -> Mac dinh 9600 bps, Slave ID = 0x01."));
    return false;
}

void sensorInit(SystemState &state) {
    // 1. Cấu hình bộ đọc ADC1 12-bit trên GPIO4 của ESP32-S3 cho cảm biến khí gas MQ
    pinMode(MQ_ADC_PIN, INPUT);
    analogReadResolution(12);
    analogSetPinAttenuation(MQ_ADC_PIN, ADC_11db);

    // 2. Cấu hình UART2 giao tiếp module RS485 tự động đảo chiều HW-0519 & dò PTA9B01
    state.modbus_baud = RS485_BAUD;
    state.modbus_slave_id = MODBUS_SLAVE_ID;
    if (!state.mock_mode) {
        sensorAutoDetectModbus(state);
    } else {
        configureModbusUart(RS485_BAUD);
    }

    // 3. Khởi tạo bộ đệm Moving Average ban đầu cho cảm biến MQ
    if (!state.mock_mode) {
        const uint16_t initMv = static_cast<uint16_t>(analogReadMilliVolts(MQ_ADC_PIN));
        for (uint8_t i = 0; i < MQ_MA_WINDOW; ++i) {
            s_mqBuffer[i] = initMv;
        }
        s_mqSum = static_cast<uint32_t>(initMv) * MQ_MA_WINDOW;
        s_mqCount = MQ_MA_WINDOW;
        const float initAoMv = static_cast<float>(initMv) * MQ_VOLTAGE_DIVIDER;
        state.mq_mv = initMv;
        state.mq_ao_mv = static_cast<uint16_t>(initAoMv + 0.5f);
        state.gas_ppm = convertGasVoltageToPpm(initAoMv / 1000.0f);
    }
}

void sensorUpdate(SystemState &state, uint32_t nowMs) {
    if (state.mock_mode) {
        updateMockSensors(state, nowMs);
        return;
    }

    updateModbusHardware(state, nowMs);
    updateMqHardware(state, nowMs);
}
