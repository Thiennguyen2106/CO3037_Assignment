#pragma once

#include <Arduino.h>

// Giao diện HTML/CSS/JS nhúng trực tiếp trong bộ nhớ Flash (PROGMEM).
// Hoạt động 100% offline trên mạng Wi-Fi cục bộ của ESP32 (không cần Internet/CDN).
const char INDEX_HTML[] PROGMEM = R"rawliteral(<!DOCTYPE html>
<html lang="vi">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1,maximum-scale=1">
<title>Kitchen Safety Node - TV1</title>
<style>
:root{
  --bg:#0f172a;--card:#1e293b;--border:#334155;--text:#f8fafc;--muted:#94a3b8;
  --ok:#10b981;--warn:#f59e0b;--danger:#ef4444;--blue:#3b82f6;
}
*{box-sizing:border-box;margin:0;padding:0}
body{
  font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif;
  background:var(--bg);color:var(--text);padding:14px;max-width:680px;margin:0 auto;
  line-height:1.45;
}
.header{display:flex;justify-content:space-between;align-items:center;gap:10px;margin-bottom:12px;flex-wrap:wrap}
.title h1{font-size:1.15rem;font-weight:700}
.title p{font-size:.8rem;color:var(--muted)}
.badges{display:flex;gap:6px;flex-wrap:wrap}
.badge{
  font-size:.73rem;font-weight:600;padding:4px 9px;border-radius:999px;
  background:var(--card);border:1px solid var(--border);color:var(--muted);
}
.badge.ok{color:#34d399;border-color:#065f46;background:rgba(16,185,129,.12)}
.badge.warn{color:#fbbf24;border-color:#92400e;background:rgba(245,158,11,.14)}
.badge.err{color:#f87171;border-color:#991b1b;background:rgba(239,68,68,.15)}

.banner{
  padding:12px 14px;border-radius:12px;margin-bottom:14px;font-weight:700;
  display:flex;justify-content:space-between;align-items:center;
  border:1px solid #065f46;background:rgba(16,185,129,.14);color:#6ee7b7;
  transition:all .2s ease;
}
.banner.warn{border-color:#b45309;background:rgba(245,158,11,.16);color:#fcd34d}
.banner.danger{
  border-color:#dc2626;background:rgba(239,68,68,.22);color:#fca5a5;
  animation:pulse 1.2s infinite;
}
@keyframes pulse{0%,100%{opacity:1}50%{opacity:.72}}

.grid{display:grid;grid-template-columns:1fr 1fr;gap:12px;margin-bottom:14px}
@media(max-width:520px){.grid{grid-template-columns:1fr}}

.card{
  background:var(--card);border:1px solid var(--border);border-radius:14px;padding:15px;
}
.card-label{font-size:.8rem;color:var(--muted);font-weight:600;text-transform:uppercase;letter-spacing:.03em}
.metric{display:flex;align-items:baseline;gap:6px;margin:8px 0 6px}
.metric-val{font-size:2.2rem;font-weight:800;font-variant-numeric:tabular-nums}
.metric-unit{font-size:1rem;color:var(--muted);font-weight:600}
.sub-info{font-size:.78rem;color:var(--muted);margin-bottom:10px}
.bar-wrap{height:8px;background:#0f172a;border-radius:999px;overflow:hidden}
.bar-fill{height:100%;width:0%;background:var(--ok);border-radius:999px;transition:width .3s ease,background .3s ease}

.section-title{font-size:.85rem;font-weight:700;color:var(--muted);margin-bottom:10px;text-transform:uppercase;letter-spacing:.03em}
.status-row{display:grid;grid-template-columns:1fr 1fr;gap:10px;margin-bottom:14px}
.state-box{
  background:var(--card);border:1px solid var(--border);border-radius:12px;
  padding:12px;display:flex;justify-content:space-between;align-items:center;
}
.state-name{font-size:.85rem;font-weight:600}
.state-sub{font-size:.73rem;color:var(--muted)}
.pill{
  font-size:.76rem;font-weight:700;padding:4px 10px;border-radius:8px;
  background:#0f172a;color:var(--muted);border:1px solid var(--border);
}
.pill.on{background:rgba(16,185,129,.18);color:#34d399;border-color:#059669}
.pill.alarm{background:rgba(239,68,68,.22);color:#fca5a5;border-color:#dc2626}

.controls{display:grid;grid-template-columns:1fr 1fr;gap:10px;margin-bottom:10px}
@media(max-width:520px){.controls,.status-row{grid-template-columns:1fr}}
button{
  appearance:none;border:1px solid var(--border);border-radius:12px;padding:13px 14px;
  font-size:.92rem;font-weight:700;cursor:pointer;color:var(--text);background:#273549;
  transition:transform .08s ease,background .15s ease,border-color .15s ease;
}
button:active{transform:scale(.98)}
button.btn-fan.active{background:#1d4ed8;border-color:#60a5fa;color:#fff}
button.btn-mute.active{background:#b45309;border-color:#fbbf24;color:#fff}
.aux-row{display:flex;gap:8px;flex-wrap:wrap;margin-bottom:14px}
.btn-sm{padding:8px 12px;font-size:.78rem;font-weight:600;background:var(--card);color:var(--muted)}
.btn-sm.active{color:#fcd34d;border-color:#b45309;background:rgba(245,158,11,.14)}

.footer{
  font-size:.75rem;color:var(--muted);background:var(--card);border:1px solid var(--border);
  border-radius:10px;padding:10px 12px;display:flex;justify-content:space-between;flex-wrap:wrap;gap:8px;
}
</style>
</head>
<body>
  <div class="header">
    <div class="title">
      <h1>Node Cảm Biến Bếp (TV1 - ESP32-S3)</h1>
      <p>On-device Web Server &bull; PT100 Modbus RS485 &bull; ESP-NOW</p>
    </div>
    <div class="badges">
      <span id="bModbus" class="badge">RS485: --</span>
      <span id="bTv3" class="badge">TV3: --</span>
      <span id="bMode" class="badge">HW LIVE</span>
    </div>
  </div>

  <div id="safetyBanner" class="banner">
    <span id="bannerText">Đang kết nối tới bo mạch ESP32-S3...</span>
    <span id="bannerSub" style="font-size:.8rem;font-weight:600"></span>
  </div>

  <div class="grid">
    <div class="card">
      <div class="card-label">Nhiệt độ khu vực bếp (T02)</div>
      <div class="metric">
        <span id="valTemp" class="metric-val">--.-</span>
        <span class="metric-unit">&deg;C</span>
      </div>
      <div id="subTemp" class="sub-info">Modbus RTU RS485 (PTA9B01 + HW-0519)</div>
      <div class="bar-wrap"><div id="barTemp" class="bar-fill"></div></div>
    </div>

    <div class="card">
      <div class="card-label">Nồng độ khí Gas / Khói (MQ)</div>
      <div class="metric">
        <span id="valGas" class="metric-val">---</span>
        <span class="metric-unit">ppm</span>
      </div>
      <div id="subGas" class="sub-info">Ngưỡng báo động: &gt; 300 ppm</div>
      <div class="bar-wrap"><div id="barGas" class="bar-fill"></div></div>
    </div>
  </div>

  <div class="section-title">Trạng thái chấp hành thực tế (Phản hồi từ YoloUNO - TV3)</div>
  <div class="status-row">
    <div class="state-box">
      <div>
        <div class="state-name">Quạt hút thông gió</div>
        <div id="subFanCmd" class="state-sub">Lệnh Web: Tự động</div>
      </div>
      <span id="pillFan" class="pill">TẮT</span>
    </div>
    <div class="state-box">
      <div>
        <div class="state-name">Còi báo động Buzzer</div>
        <div id="subBuzzerCmd" class="state-sub">Lệnh Web: Tự động</div>
      </div>
      <span id="pillBuzzer" class="pill">TẮT</span>
    </div>
  </div>

  <div class="section-title">Can thiệp khẩn cấp tại chỗ (T07 &rarr; T06)</div>
  <div class="controls">
    <button id="btnForceFan" class="btn-fan" onclick="sendCmd('toggle_fan')">
      Ép Bật Quạt Hút: TẮT
    </button>
    <button id="btnMuteBuzzer" class="btn-mute" onclick="sendCmd('toggle_mute')">
      Ngắt Còi Báo Nhầm: TẮT
    </button>
  </div>

  <div class="aux-row">
    <button class="btn-sm" onclick="sendCmd('reset')">Trở về chế độ Tự động</button>
    <button id="btnMock" class="btn-sm" onclick="sendCmd('toggle_mock')">Chế độ Giả lập (Mock): TẮT</button>
    <button id="btnMockAlarm" class="btn-sm" style="display:none" onclick="sendCmd('toggle_mock_alarm')">Test Cảnh báo Gas cao</button>
  </div>

  <div class="footer">
    <span id="ftPkt">Gói tin #0 | TX OK: 0 | ACK TV3: 0</span>
    <span id="ftSys">Uptime: 0s</span>
  </div>

<script>
let busy = false;

function render(d) {
  const tempEl = document.getElementById('valTemp');
  const gasEl = document.getElementById('valGas');

  if (d.temp_valid) {
    tempEl.textContent = Number(d.temp).toFixed(1);
  } else {
    tempEl.textContent = 'ERR';
  }
  gasEl.textContent = d.gas_ppm;

  document.getElementById('subTemp').textContent = d.mock_mode
    ? ('Mô phỏng (PT100: ' + Number(d.pt100_ohm || 0).toFixed(1) + ' Ω)')
    : (d.temp_valid
        ? ('PT100: ' + Number(d.pt100_ohm || 0).toFixed(1) + ' Ω | OK: ' + d.mb_ok + ' (Lỗi: ' + d.mb_err + ')')
        : ('Đang dò PTA9B01 (ID ' + (d.mb_id || 1) + ', ' + (d.mb_baud || 9600) + ' bps) | Lỗi: ' + d.mb_err));
  document.getElementById('subGas').textContent =
    'GPIO4: ' + d.mq_mv + ' mV (AO: ' + (d.mq_ao_mv || d.mq_mv) + ' mV) | Ngưỡng: 300 ppm';

  const tPct = d.temp_valid ? Math.min(100, Math.max(0, (d.temp / 80) * 100)) : 0;
  const barT = document.getElementById('barTemp');
  barT.style.width = tPct + '%';
  barT.style.background = d.temp >= 60 ? 'var(--danger)' : (d.temp >= 45 ? 'var(--warn)' : 'var(--ok)');

  const gPct = Math.min(100, Math.max(0, (d.gas_ppm / 600) * 100));
  const barG = document.getElementById('barGas');
  barG.style.width = gPct + '%';
  barG.style.background = d.gas_ppm >= 300 ? 'var(--danger)' : (d.gas_ppm >= 200 ? 'var(--warn)' : 'var(--ok)');

  const bModbus = document.getElementById('bModbus');
  if (d.mock_mode) {
    bModbus.textContent = 'RS485: MOCK';
    bModbus.className = 'badge warn';
  } else if (d.temp_valid) {
    bModbus.textContent = 'RS485: OK';
    bModbus.className = 'badge ok';
  } else {
    bModbus.textContent = 'RS485: MẤT TÍN HIỆU';
    bModbus.className = 'badge err';
  }

  const bTv3 = document.getElementById('bTv3');
  if (d.tv3_online) {
    bTv3.textContent = 'TV3: ĐÃ KẾT NỐI';
    bTv3.className = 'badge ok';
  } else {
    bTv3.textContent = d.last_tx_ok ? 'TV3: CHỜ ACK' : 'TV3: NGOẠI TUYẾN';
    bTv3.className = 'badge warn';
  }

  const bMode = document.getElementById('bMode');
  bMode.textContent = d.mock_mode ? 'MOCK MODE' : 'PHẦN CỨNG THẬT';
  bMode.className = d.mock_mode ? 'badge warn' : 'badge ok';

  const banner = document.getElementById('safetyBanner');
  const bTxt = document.getElementById('bannerText');
  const bSub = document.getElementById('bannerSub');
  if (d.gas_ppm >= 300 || (d.temp_valid && d.temp >= 60)) {
    banner.className = 'banner danger';
    bTxt.textContent = 'BÁO ĐỘNG ĐỎ: PHÁT HIỆN NGUY CƠ RÒ RỈ KHÍ GAS / NHIỆT CAO!';
    bSub.textContent = d.gas_ppm + ' ppm';
  } else if (d.gas_ppm >= 200 || (d.temp_valid && d.temp >= 45)) {
    banner.className = 'banner warn';
    bTxt.textContent = 'CẢNH BÁO SỚM: Nồng độ khí gas hoặc nhiệt độ bếp đang tăng';
    bSub.textContent = d.gas_ppm + ' ppm';
  } else {
    banner.className = 'banner';
    bTxt.textContent = 'TRẠNG THÁI BẾP AN TOÀN — Hệ thống giám sát hoạt động ổn định';
    bSub.textContent = 'Ổn định';
  }

  const pillFan = document.getElementById('pillFan');
  pillFan.textContent = d.fan_is_on ? 'ĐANG CHẠY' : 'ĐANG TẮT';
  pillFan.className = d.fan_is_on ? 'pill on' : 'pill';
  document.getElementById('subFanCmd').textContent = d.cmd_force_fan ? 'Lệnh Web: ÉP BẬT QUẠT' : 'Lệnh Web: Tự động';

  const pillBuz = document.getElementById('pillBuzzer');
  pillBuz.textContent = d.buzzer_is_on ? 'ĐANG HÚ' : 'ĐANG TẮT';
  pillBuz.className = d.buzzer_is_on ? 'pill alarm' : 'pill';
  document.getElementById('subBuzzerCmd').textContent = d.cmd_mute_buzzer ? 'Lệnh Web: ĐÃ NGẮT CÒI' : 'Lệnh Web: Tự động';

  const btnFan = document.getElementById('btnForceFan');
  btnFan.className = d.cmd_force_fan ? 'btn-fan active' : 'btn-fan';
  btnFan.textContent = 'Ép Bật Quạt Hút: ' + (d.cmd_force_fan ? 'ĐANG BẬT' : 'TẮT');

  const btnMute = document.getElementById('btnMuteBuzzer');
  btnMute.className = d.cmd_mute_buzzer ? 'btn-mute active' : 'btn-mute';
  btnMute.textContent = 'Ngắt Còi Báo Nhầm: ' + (d.cmd_mute_buzzer ? 'ĐÃ NGẮT' : 'TẮT');

  const btnMock = document.getElementById('btnMock');
  btnMock.className = d.mock_mode ? 'btn-sm active' : 'btn-sm';
  btnMock.textContent = 'Chế độ Giả lập (Mock): ' + (d.mock_mode ? 'BẬT' : 'TẮT');

  const btnMockAlarm = document.getElementById('btnMockAlarm');
  btnMockAlarm.style.display = d.mock_mode ? 'inline-block' : 'none';
  btnMockAlarm.className = d.mock_alarm ? 'btn-sm active' : 'btn-sm';
  btnMockAlarm.textContent = d.mock_alarm ? 'Đang giả lập Rò Gas (>400 ppm)' : 'Test Cảnh báo Gas cao';

  document.getElementById('ftPkt').textContent =
    'Gói #' + d.packet_id + ' | ESP-NOW TX OK: ' + d.tx_ok + ' (Lỗi: ' + d.tx_fail + ') | ACK từ TV3: ' + d.ack_cnt;
  document.getElementById('ftSys').textContent =
    'Thiết bị xem: ' + d.clients + ' | Uptime: ' + d.uptime_s + 's';
}

async function pollStatus() {
  if (busy) return;
  const ctrl = new AbortController();
  const timer = setTimeout(() => ctrl.abort(), 1800);
  try {
    const res = await fetch('/api/status', { signal: ctrl.signal, cache: 'no-store' });
    if (res.ok) {
      const data = await res.json();
      render(data);
    }
  } catch (e) {
    document.getElementById('bannerText').textContent = 'Mất kết nối tạm thời tới ESP32 Web Server...';
  } finally {
    clearTimeout(timer);
  }
}

async function sendCmd(action) {
  busy = true;
  try {
    const res = await fetch('/api/control?action=' + encodeURIComponent(action), {
      method: 'POST',
      cache: 'no-store'
    });
    if (res.ok) {
      const data = await res.json();
      render(data);
    }
  } catch (e) {
    console.error(e);
  } finally {
    busy = false;
  }
}

pollStatus();
setInterval(pollStatus, 1000);
</script>
</body>
</html>
)rawliteral";
