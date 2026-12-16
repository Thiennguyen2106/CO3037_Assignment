import json
import logging
import random
import time

SCENARIOS = ("normal", "gas_rise", "leak_away", "hissing", "smoke_alarm")

class MockSource:
    def __init__(self, scenario="normal"):
        self.scenario = scenario
        self.t = 0
        self.fan = False
        self.buzzer = False
        self.fan_override = None
        self.buzzer_override = None

    def read(self):
        """Chặn 1 giây rồi trả một dòng JSON giống YoloUNO."""
        time.sleep(1)
        self.t += 1
        gas = 100 + random.randint(0, 50)
        present, audio = True, "normal"
        if self.scenario == "gas_rise":
            gas = min(100 + self.t * 10, 600)
        elif self.scenario == "leak_away":
            gas, present = 400 + random.randint(0, 50), False
        elif self.scenario == "hissing":
            audio = "gas_hissing"
        elif self.scenario == "smoke_alarm":
            audio = "smoke_alarm"

        danger = (gas > 300) or (audio != "normal")
        self.fan = danger if self.fan_override is None else self.fan_override
        self.buzzer = danger if self.buzzer_override is None else self.buzzer_override

        return json.dumps({
            "temp": round(30 + random.random() * 5, 1),
            "gas": gas,
            "ble_present": present,
            "audio_event": audio,
            "fan_state": self.fan,
            "buzzer_state": self.buzzer,
        })

    def write(self, cmd):
        logging.info("[MOCK] nhận lệnh: %s", cmd)
        try:
            c = json.loads(cmd)
            if "cmd_fan" in c:
                self.fan_override = c["cmd_fan"]
                self.fan = self.fan_override
            if "cmd_buzzer" in c:
                self.buzzer_override = c["cmd_buzzer"]
                self.buzzer = self.buzzer_override
        except json.JSONDecodeError:
            pass

