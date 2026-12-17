#pragma once

#include <Arduino.h>
#include "protocol.h"

// Khởi tạo giao thức ESP-NOW và đăng ký Peer YoloUNO (TV3) trên cùng kênh Wi-Fi SoftAP
bool espnowInit(SystemState &state);

// Đóng gói và bắn ngay lập tức 1 gói SensorPacket sang TV3 (dùng cả cho định kỳ 1s và khi bấm nút khẩn cấp)
bool espnowSendNow(SystemState &state);

// Điều phối gửi định kỳ 1s/lần và đồng bộ trạng thái phản hồi AckStatusPacket từ TV3
void espnowUpdate(SystemState &state, uint32_t nowMs);
