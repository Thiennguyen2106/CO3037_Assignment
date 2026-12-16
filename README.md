# CO3037 IoT Assignment – Smart Dorm Kitchen Safety & Gas Leak Monitor (Member 2)

Local IoT Gateway, CoreIOT Cloud Integration, and Gemini LLM Virtual Assistant (**T08, T11, T12, T13, N01**).

## Structure
- `gateway/main.py` – Main entry point (Serial/Mock reader, MQTT publisher, local AI Web UI at `http://127.0.0.1:8000`, Telegram bot polling).
- `gateway/cloud.py` – CoreIOT MQTT telemetry publisher & bidirectional RPC handler (`setFan`, `getFan`, `setBuzzer`, `getBuzzer`).
- `gateway/ai_agent.py` – Gemini AI Agent (time-series diagnosis, predictive fan activation, Function Calling, multi-step sequences, Cooking Mode, safety reports).
- `gateway/parser.py` – JSON telemetry validator.
- `gateway/config.py` – Environment-based configuration.
- `gateway/src/serialSrc.py` – USB Serial reader/writer with auto-reconnect (`115200` baud).
- `gateway/src/mock.py` – Mock sensor source for offline testing (`normal`, `gas_rise`, `leak_away`, `hissing`, `smoke_alarm`).

## Setup & Usage
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

cd gateway
$env:SERIAL_PORT="COM9"
$env:COREIOT_TOKEN="<YOUR_COREIOT_ACCESS_TOKEN>"
$env:GEMINI_API_KEY="<YOUR_GEMINI_API_KEY>"
$env:TELEGRAM_BOT_TOKEN="<YOUR_TELEGRAM_BOT_TOKEN>"
$env:TELEGRAM_CHAT_ID="<YOUR_TELEGRAM_CHAT_ID>"

# Run with real YoloUNO hardware (default)
python main.py

# Or run with mock sensor data
python main.py --source mock --scenario gas_rise
```

## Telegram Bot Commands
- `/ai` – Instant AI diagnosis & live sensor readings; `/ai <prompt>` for Q&A, device control, or multi-step timed sequences.
- `/cooking [minutes|off]` – Cooking Mode (temporarily raises gas threshold to 450 ppm and turns on exhaust fan).
- `/schedule <request|list|clear>` – Natural-language timed sequences and schedules.
- `/report` – Full kitchen safety & trend report.
