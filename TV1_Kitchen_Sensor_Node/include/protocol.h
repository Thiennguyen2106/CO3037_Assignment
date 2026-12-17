#pragma once

#include <Arduino.h>
#include <stdint.h>

// ============================================================================
// ĐẶC TẢ GIAO THỨC TRUYỀN TIN 1: TV1 (ESP32 Bếp) <-> TV3 (YoloUNO Phòng)
// Đóng gói nhị phân C Struct (không padding) để đảm bảo độ trễ < 10ms qua ESP-NOW
// ============================================================================

// 1. Gói dữ liệu từ TV1 (ESP32 phụ) bắn sang TV3 (YoloUNO) định kỳ 1s/lần hoặc tức thì khi bấm nút
typedef struct __attribute__((packed)) {
    uint32_t packet_id;         // Số thứ tự gói tin (0, 1, 2...) phục vụ đo rớt gói
    float temperature;          // Nhiệt độ đọc từ Modbus RS485 (Ví dụ: 33.5 °C)
    uint16_t gas_ppm;           // Nồng độ khí gas từ cảm biến MQ (Ví dụ: 145 ppm)
    bool cmd_force_fan;         // Lệnh từ Web Server T07: true = ép bật quạt hút
    bool cmd_mute_buzzer;       // Lệnh từ Web Server T07: true = tắt còi khi báo nhầm
} SensorPacket;

// 2. Gói phản hồi từ TV3 gửi ngược về TV1 (Cập nhật trạng thái chấp hành thực tế lên Web T07)
typedef struct __attribute__((packed)) {
    bool fan_is_on;             // Trạng thái thực tế của Relay quạt hút bên TV3
    bool buzzer_is_on;          // Trạng thái thực tế của Còi Buzzer bên TV3
} AckStatusPacket;

// Kiểm tra kích thước đóng gói nhị phân ngay lúc biên dịch để tránh lệch byte với TV3
static_assert(sizeof(SensorPacket) == 12, "SensorPacket phai co kich thuoc dung 12 bytes!");
static_assert(sizeof(AckStatusPacket) == 2, "AckStatusPacket phai co kich thuoc dung 2 bytes!");

// ============================================================================
// TRẠNG THÁI VẬN HÀNH TRUNG TÂM CỦA NODE TV1
// ============================================================================
struct SystemState {
    // Dữ liệu đo từ cảm biến tại bếp (T02 PTA9B01 + MQ)
    float temperature;
    float pt100_ohm;
    bool temp_valid;
    uint16_t gas_ppm;
    uint16_t mq_mv;             // Điện áp đo tại chân GPIO4 sau phân áp (mV)
    uint16_t mq_ao_mv;          // Điện áp thực tại chân AO cảm biến MQ trước phân áp (mV)
    uint8_t modbus_slave_id;
    uint32_t modbus_baud;
    uint32_t modbus_ok_count;
    uint32_t modbus_err_count;

    // Lệnh điều khiển từ giao diện On-device Web Server (T07)
    bool cmd_force_fan;
    bool cmd_mute_buzzer;

    // Trạng thái chấp hành thực tế do TV3 phản hồi về (T06 -> T07)
    bool fan_is_on;
    bool buzzer_is_on;

    // Thống kê đường truyền ESP-NOW (T06)
    uint32_t packet_id;
    uint32_t tx_ok_count;
    uint32_t tx_fail_count;
    uint32_t ack_rx_count;
    bool last_tx_ok;
    bool tv3_online;
    uint32_t last_ack_ms;
    uint8_t last_tv3_mac[6];

    // Chế độ giả lập phục vụ kiểm thử nhanh
    bool mock_mode;
    bool mock_alarm_test;       // Cho phép giả lập tình huống rò rỉ gas cao để test giao diện & lệnh
};
