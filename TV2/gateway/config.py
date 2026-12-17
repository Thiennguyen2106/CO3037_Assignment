import os

SERIAL_PORT = os.getenv("SERIAL_PORT", "COM3")
BAUDRATE = 115200

MQTT_HOST = "app.coreiot.io"
MQTT_PORT = 1883
ACCESS_TOKEN = os.getenv("COREIOT_TOKEN", "")
TELEMETRY_TOPIC = "v1/devices/me/telemetry"

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
GEMINI_MODEL = "gemini-3.5-flash-lite"
AI_DIAGNOSIS_INTERVAL = 60.0

TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "")

PUBLISH_INTERVAL = 1.0

