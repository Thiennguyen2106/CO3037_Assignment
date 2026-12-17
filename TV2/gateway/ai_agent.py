from collections import deque
from datetime import datetime
import json
import logging
import ssl
import threading
import time
import urllib.request

import config

_SSL_CTX = ssl._create_unverified_context()


class AIAgent:
    def __init__(self, send_cmd_fn):
        self.send_cmd = send_cmd_fn
        self.history = deque(maxlen=60)
        self.latest_diagnosis = "Initializing AI diagnosis..."
        self.last_run = 0.0
        self.alert_count = 0
        self.rules = {
            "gas_threshold": 300,
            "empty_gas_threshold": 200,
            "alert_interval": 5.0,
            "alert_enabled": True,
        }
        self._task_seq = 0
        self.active_tasks = {}  # id -> {"label": str, "stop": Event}
        self._lock = threading.Lock()
        self.cooking_until = 0.0
        self._pre_cooking_threshold = 300

    def add_sample(self, data):
        self.history.append(data)

    def _call_gemini(self, payload):
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{config.GEMINI_MODEL}:generateContent?key={config.GEMINI_API_KEY}"
        )
        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=45, context=_SSL_CTX) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def _ask_gemini(self, prompt, json_mode=False):
        payload = {"contents": [{"parts": [{"text": prompt}]}]}
        if json_mode:
            payload["generationConfig"] = {"responseMimeType": "application/json"}
        data = self._call_gemini(payload)
        return data["candidates"][0]["content"]["parts"][0]["text"].strip()

    def _trend_summary(self):
        if not self.history:
            return "No history yet."
        gases = [d["gas"] for d in self.history]
        temps = [d["temp"] for d in self.history]
        return (
            f"Recent trend ({len(self.history)} samples): gas min={min(gases)}, max={max(gases)}, "
            f"avg={sum(gases)//len(gases)}, delta={gases[-1]-gases[0]:+d} ppm; "
            f"temp min={min(temps)}, max={max(temps)} C."
        )

    def maybe_diagnose(self):
        if not config.GEMINI_API_KEY or not self.history:
            return self.latest_diagnosis
        if time.time() - self.last_run < config.AI_DIAGNOSIS_INTERVAL:
            return self.latest_diagnosis
        self.last_run = time.time()

        last = self.history[-1]
        trend = self._trend_summary()
        prompt = (
            f"{trend} Current: gas={last['gas']}ppm, temp={last['temp']}C, "
            f"occupied={last['ble_present']}, audio={last['audio_event']}. "
            'Return JSON: {"diagnosis": "1 short English sentence <=12 words", "preemptive_fan": true/false}. '
            f"Set preemptive_fan=true if gas is rising rapidly (delta>=80) even if <= {self.rules['gas_threshold']}ppm."
        )
        try:
            res = json.loads(self._ask_gemini(prompt, json_mode=True))
            self.latest_diagnosis = res.get("diagnosis", self.latest_diagnosis).strip()
            logging.info("[AI Diagnosis] %s", self.latest_diagnosis)
            if res.get("preemptive_fan") and not last.get("fan_state"):
                self.send_cmd(fan=True)
                self._send_telegram(f"🤖 [AI Predictive Action]\n{self.latest_diagnosis}\n-> Pre-emptively turned ON exhaust fan!")
        except Exception as e:
            logging.warning("Gemini error: %s", e)
        return self.latest_diagnosis

    def _send_telegram(self, text):
        if not config.TELEGRAM_BOT_TOKEN or not config.TELEGRAM_CHAT_ID:
            return
        url = f"https://api.telegram.org/bot{config.TELEGRAM_BOT_TOKEN}/sendMessage"
        body = json.dumps({"chat_id": config.TELEGRAM_CHAT_ID, "text": text}).encode("utf-8")
        req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
        urllib.request.urlopen(req, timeout=15, context=_SSL_CTX).close()

    # --- Advanced Services: Sequences, Cooking Mode, Schedules, Safety Report ---

    def _register_task(self, label):
        with self._lock:
            self._task_seq += 1
            tid = self._task_seq
            evt = threading.Event()
            self.active_tasks[tid] = {"label": label, "stop": evt}
            return tid, evt

    def _finish_task(self, tid):
        with self._lock:
            self.active_tasks.pop(tid, None)

    def cancel_all_tasks(self):
        with self._lock:
            count = len(self.active_tasks)
            for t in self.active_tasks.values():
                t["stop"].set()
            self.active_tasks.clear()
        if self.cooking_until > time.time():
            self.cooking_until = 0.0
            self.rules["gas_threshold"] = self._pre_cooking_threshold
            self.send_cmd(fan=False)
        return count

    def list_tasks_text(self):
        with self._lock:
            if not self.active_tasks:
                return "No active schedules or sequences."
            return "\n".join(f"• #{tid}: {t['label']}" for tid, t in self.active_tasks.items())

    def start_sequence(self, steps, label="Custom Sequence"):
        tid, stop_evt = self._register_task(label)

        def runner():
            try:
                logging.info("[Sequence #%d START] %s (%d steps)", tid, label, len(steps))
                for step in steps:
                    if stop_evt.is_set():
                        return
                    fan = step.get("fan")
                    buzzer = step.get("buzzer")
                    if fan is not None or buzzer is not None:
                        self.send_cmd(fan=fan, buzzer=buzzer)
                    if step.get("notify"):
                        self._send_telegram(f"⏱ [{label}] {step['notify']}")
                    dur = float(step.get("duration_sec", 0) or 0)
                    if dur > 0 and stop_evt.wait(dur):
                        return
                logging.info("[Sequence #%d DONE] %s", tid, label)
                if len(steps) >= 2:
                    self._send_telegram(f"✅ Completed sequence: {label}")
            finally:
                self._finish_task(tid)

        threading.Thread(target=runner, daemon=True).start()
        return tid

    def start_cooking_mode(self, minutes=15):
        minutes = max(1, min(120, int(minutes)))
        self._pre_cooking_threshold = self.rules["gas_threshold"] if self.cooking_until <= time.time() else self._pre_cooking_threshold
        self.rules["gas_threshold"] = max(450, self._pre_cooking_threshold)
        self.cooking_until = time.time() + minutes * 60
        self.send_cmd(fan=True)

        tid, stop_evt = self._register_task(f"Cooking Mode ({minutes} min)")

        def timer():
            try:
                if not stop_evt.wait(minutes * 60):
                    self.cooking_until = 0.0
                    self.rules["gas_threshold"] = self._pre_cooking_threshold
                    self.send_cmd(fan=False)
                    self._send_telegram(
                        f"🍳 Cooking Mode ended ({minutes} min).\n"
                        f"• Gas threshold restored to {self.rules['gas_threshold']} ppm\n"
                        f"• Exhaust Fan turned OFF"
                    )
            finally:
                self._finish_task(tid)

        threading.Thread(target=timer, daemon=True).start()
        return (
            f"🍳 Cooking Mode ON for {minutes} min!\n"
            f"• Gas threshold raised to {self.rules['gas_threshold']} ppm (reduce false alarms)\n"
            f"• Exhaust Fan turned ON\n"
            f"• Will auto-restore after {minutes} min (send `/cooking off` to stop early)."
        )

    def stop_cooking_mode(self):
        if self.cooking_until <= time.time():
            return "Cooking Mode is not active."
        self.cooking_until = 0.0
        self.rules["gas_threshold"] = self._pre_cooking_threshold
        self.send_cmd(fan=False)
        with self._lock:
            for tid, t in list(self.active_tasks.items()):
                if t["label"].startswith("Cooking Mode"):
                    t["stop"].set()
                    self.active_tasks.pop(tid, None)
        return f"🍳 Cooking Mode stopped. Gas threshold restored to {self.rules['gas_threshold']} ppm, Fan OFF."

    def build_report(self):
        last = self.history[-1] if self.history else {}
        cooking_str = (
            f"ON ({int((self.cooking_until - time.time()) // 60) + 1}m left)"
            if self.cooking_until > time.time()
            else "OFF"
        )
        return (
            f"📊 [KITCHEN SAFETY REPORT]\n"
            f"• Current: Gas {last.get('gas', 'N/A')} ppm | Temp {last.get('temp', 'N/A')} °C\n"
            f"• Presence: {'Occupied' if last.get('ble_present') else 'Empty'} | Audio: {last.get('audio_event', 'N/A')}\n"
            f"• Devices: Fan {'ON' if last.get('fan_state') else 'OFF'} | Buzzer {'ON' if last.get('buzzer_state') else 'OFF'}\n"
            f"• {self._trend_summary()}\n"
            f"• Total Alerts Triggered: {self.alert_count}\n"
            f"• Cooking Mode: {cooking_str}\n"
            f"• Rules: gas>{self.rules['gas_threshold']} (occupied), gas>{self.rules['empty_gas_threshold']} (empty), "
            f"interval={self.rules['alert_interval']}s, enabled={self.rules['alert_enabled']}\n"
            f"• Active Tasks:\n{self.list_tasks_text()}\n"
            f"• AI Diagnosis: {self.latest_diagnosis}"
        )

    # --- Gemini Function Calling ---

    def handle_user_command(self, text):
        if not config.GEMINI_API_KEY:
            return "GEMINI_API_KEY is not set."
        last = self.history[-1] if self.history else {}
        now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        ctx = (
            f"Current local time: {now_str}. "
            f"Current alert rules: {json.dumps(self.rules)}. "
            f"Active tasks: {self.list_tasks_text()}. "
            f"{self._trend_summary()} "
            f"Live sensor state: gas={last.get('gas', 'N/A')} ppm, temp={last.get('temp', 'N/A')} C, "
            f"occupied={last.get('ble_present', 'N/A')}, audio={last.get('audio_event', 'N/A')}, "
            f"fan={last.get('fan_state', 'N/A')}, buzzer={last.get('buzzer_state', 'N/A')}."
        )
        tools = [{
            "functionDeclarations": [
                {
                    "name": "control_devices",
                    "description": "Immediately turn exhaust fan or buzzer ON/OFF, or send a sensor report to Telegram.",
                    "parameters": {
                        "type": "OBJECT",
                        "properties": {
                            "fan": {"type": "BOOLEAN"},
                            "buzzer": {"type": "BOOLEAN"},
                            "send_telegram": {"type": "BOOLEAN"},
                        },
                    },
                },
                {
                    "name": "run_action_sequence",
                    "description": (
                        "Execute a multi-step timed sequence or delayed schedule of fan/buzzer actions "
                        "(e.g. 'turn fan on 5s, off 2s, on 3s' or 'wait 60s then turn fan off'). "
                        "Each step sets fan/buzzer (optional) and waits duration_sec seconds before the next step."
                    ),
                    "parameters": {
                        "type": "OBJECT",
                        "properties": {
                            "label": {"type": "STRING"},
                            "steps": {
                                "type": "ARRAY",
                                "items": {
                                    "type": "OBJECT",
                                    "properties": {
                                        "fan": {"type": "BOOLEAN"},
                                        "buzzer": {"type": "BOOLEAN"},
                                        "duration_sec": {"type": "NUMBER"},
                                        "notify": {"type": "STRING"},
                                    },
                                },
                            },
                        },
                        "required": ["steps"],
                    },
                },
                {
                    "name": "update_alert_rules",
                    "description": "Update dynamic alert thresholds or Telegram alert interval/enable state.",
                    "parameters": {
                        "type": "OBJECT",
                        "properties": {
                            "gas_threshold": {"type": "INTEGER"},
                            "empty_gas_threshold": {"type": "INTEGER"},
                            "alert_interval": {"type": "NUMBER"},
                            "alert_enabled": {"type": "BOOLEAN"},
                        },
                    },
                },
                {
                    "name": "manage_services",
                    "description": "Start/stop Cooking Mode or cancel all active schedules/sequences.",
                    "parameters": {
                        "type": "OBJECT",
                        "properties": {
                            "cooking_minutes": {"type": "INTEGER", "description": "Start cooking mode for N minutes (0 to stop)."},
                            "cancel_all_tasks": {"type": "BOOLEAN"},
                        },
                    },
                },
            ]
        }]
        contents = [{"role": "user", "parts": [{"text": f"{ctx}\nUser: {text}"}]}]
        data = self._call_gemini({"contents": contents, "tools": tools})
        model_msg = data["candidates"][0]["content"]
        parts = model_msg["parts"]
        fn_responses = []
        for p in parts:
            if "functionCall" in p:
                fn = p["functionCall"]["name"]
                args = p["functionCall"].get("args", {})
                if fn == "control_devices":
                    if "fan" in args or "buzzer" in args:
                        self.send_cmd(fan=args.get("fan"), buzzer=args.get("buzzer"))
                    if args.get("send_telegram"):
                        self._send_telegram(self.build_report())
                    result = {"status": "ok", "executed": args}
                elif fn == "run_action_sequence":
                    steps = args.get("steps", [])
                    label = args.get("label") or "AI Sequence"
                    tid = self.start_sequence(steps, label)
                    result = {"status": "started", "task_id": tid, "steps": len(steps)}
                elif fn == "update_alert_rules":
                    for k in self.rules:
                        if k in args and args[k] is not None:
                            self.rules[k] = args[k]
                    logging.info("[AI Rules Updated] %s", self.rules)
                    result = {"status": "ok", "rules": self.rules}
                elif fn == "manage_services":
                    out = {}
                    if args.get("cancel_all_tasks"):
                        out["cancelled"] = self.cancel_all_tasks()
                    if "cooking_minutes" in args and args["cooking_minutes"] is not None:
                        mins = int(args["cooking_minutes"])
                        out["cooking"] = self.start_cooking_mode(mins) if mins > 0 else self.stop_cooking_mode()
                    result = {"status": "ok", **out}
                else:
                    result = {"error": "unknown function"}
                fn_responses.append({"functionResponse": {"name": fn, "response": result}})

        if fn_responses:
            contents.append(model_msg)
            contents.append({"role": "user", "parts": fn_responses})
            data = self._call_gemini({"contents": contents, "tools": tools})
            parts = data["candidates"][0]["content"]["parts"]

        return "\n".join(p["text"].strip() for p in parts if "text" in p) or "Done."
