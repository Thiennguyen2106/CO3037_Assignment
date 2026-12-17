import json
import logging

REQUIRED = ("temp", "gas", "ble_present", "audio_event", "fan_state", "buzzer_state")
AUDIO_LABELS = ("normal", "gas_hissing", "smoke_alarm")


def parse_line(line):
    """Trả về dict hợp lệ hoặc None nếu dòng lỗi."""
    try:
        data = json.loads(line)
    except (json.JSONDecodeError, TypeError):
        logging.warning("JSON hỏng: %r", line)
        return None
    if not isinstance(data, dict):
        return None
    missing = [k for k in REQUIRED if k not in data]
    if missing:
        logging.warning("Missing Field %s", missing)
        return None
    if data["audio_event"] not in AUDIO_LABELS:
        logging.warning("audio_event lạ: %r", data["audio_event"])
        return None
    try:
        float(data["temp"])
        float(data["gas"])
    except (ValueError, TypeError):
        logging.warning("temp/gas không phải số")
        return None
    return data

