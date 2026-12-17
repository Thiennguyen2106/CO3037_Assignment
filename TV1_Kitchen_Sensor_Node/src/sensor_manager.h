#pragma once

#include <Arduino.h>
#include "protocol.h"

// Khởi tạo giao tiếp UART2 + HW-0519 cho cảm biến PT100 PTA9B01 (T02) và ADC1 (GPIO4) cho cảm biến MQ
void sensorInit(SystemState &state);

// Tự động quét Baud rate & Slave ID của module PTA9B01 qua địa chỉ Broadcast 0xFF
bool sensorAutoDetectModbus(SystemState &state);

// Cập nhật dữ liệu cảm biến theo cơ chế non-blocking (không làm nghẽn Web Server & ESP-NOW)
void sensorUpdate(SystemState &state, uint32_t nowMs);
