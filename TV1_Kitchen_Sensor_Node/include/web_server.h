#pragma once

#include <Arduino.h>
#include "protocol.h"

// Khởi tạo Wi-Fi SoftAP (chế độ AP_STA đồng bộ kênh ESP-NOW), mDNS và định tuyến HTTP Web Server (T07)
bool webServerInit(SystemState &state);

// Xử lý các yêu cầu HTTP không chặn (gọi liên tục trong loop)
void webServerUpdate();
