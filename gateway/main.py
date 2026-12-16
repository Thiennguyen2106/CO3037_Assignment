import argparse
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import logging
import queue
import ssl
import threading
import time
import urllib.parse
import urllib.request

import config
from ai_agent import AIAgent
from cloud import CloudClient
from parser import parse_line

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

q = queue.Queue(maxsize=100)
source = None


def send_command(fan=None, buzzer=None):
    """Send command to TV3 via Serial/Mock."""
    cmd = {}
    if fan is not None:
        cmd["cmd_fan"] = fan
    if buzzer is not None:
        cmd["cmd_buzzer"] = buzzer
    payload = json.dumps(cmd)
    logging.info("-> Serial: %s", payload)
    source.write(payload)


def reader():
    while True:
        try:
            raw = source.read()
            if not raw:
                continue
            data = parse_line(raw)
        except Exception as e:
            logging.error("Source read error: %s (reconnecting...)", e)
            time.sleep(2)
            if hasattr(source, "reconnect"):
                try:
                    source.reconnect()
                except Exception:
                    pass
            continue
        if data is None:
            continue
        if q.full():
            q.get_nowait()
        q.put(data)


def publisher(cloud, ai):
    last_alert = 0.0
    while True:
        data = q.get()
        while not q.empty():  # luôn lấy gói mới nhất, tránh trễ hàng đợi
            data = q.get_nowait()
        ai.add_sample(data)
        if time.time() - ai.last_run >= config.AI_DIAGNOSIS_INTERVAL:
            threading.Thread(target=ai.maybe_diagnose, daemon=True).start()
        cloud.publish(data, extra={"llm_diagnosis": ai.latest_diagnosis})
        danger = (
            (data["gas"] > ai.rules["gas_threshold"])
            or (data["gas"] > ai.rules["empty_gas_threshold"] and not data["ble_present"])
            or (data["audio_event"] != "normal")
        )
        if ai.rules["alert_enabled"] and danger and time.time() - last_alert >= ai.rules["alert_interval"]:
            last_alert = time.time()
            ai.alert_count += 1
            msg = (
                f"=== GAS LEAK ALERT! ===\n"
                f"• Gas Level: {data['gas']} ppm\n"
                f"• Temperature: {data['temp']} °C\n"
                f"• Presence: {'Occupied' if data['ble_present'] else 'Empty'}\n"
                f"• Audio: {data['audio_event']}"
            )
            threading.Thread(target=ai._send_telegram, args=(msg,), daemon=True).start()
        time.sleep(config.PUBLISH_INTERVAL)


def _register_telegram_commands(base, ctx):
    commands = [
        {"command": "ai", "description": "AI diagnosis, Q&A & multi-step control"},
        {"command": "cooking", "description": "Cooking Mode (e.g. /cooking 15 or /cooking off)"},
        {"command": "schedule", "description": "Timed sequence / schedule (or /schedule clear)"},
        {"command": "report", "description": "Full kitchen safety & trend report"},
    ]
    try:
        req = urllib.request.Request(
            f"{base}/setMyCommands",
            data=json.dumps({"commands": commands}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        urllib.request.urlopen(req, timeout=15, context=ctx).close()
        logging.info("Telegram bot menu commands registered.")
    except Exception as e:
        logging.warning("Failed to register Telegram commands: %s", e)


def telegram_bot_loop(ai):
    if not config.TELEGRAM_BOT_TOKEN or not config.TELEGRAM_CHAT_ID:
        logging.info("TELEGRAM_BOT_TOKEN/CHAT_ID not set; Telegram bot polling disabled.")
        return
    offset = 0
    ctx = ssl._create_unverified_context()
    base = f"https://api.telegram.org/bot{config.TELEGRAM_BOT_TOKEN}"
    _register_telegram_commands(base, ctx)
    while True:
        try:
            url = f"{base}/getUpdates?offset={offset}&timeout=20"
            with urllib.request.urlopen(url, timeout=25, context=ctx) as resp:
                updates = json.loads(resp.read().decode("utf-8")).get("result", [])
            for u in updates:
                offset = u["update_id"] + 1
                msg = u.get("message", {})
                if str(msg.get("chat", {}).get("id")) != str(config.TELEGRAM_CHAT_ID):
                    continue
                text = (msg.get("text") or "").strip()
                if not text:
                    continue
                low = text.lower()
                if low == "/ai":
                    last = ai.history[-1] if ai.history else {}
                    reply = (
                        f"🤖 [AI Diagnosis]\n{ai.latest_diagnosis}\n\n"
                        f"• Gas: {last.get('gas', 'N/A')} ppm | Temp: {last.get('temp', 'N/A')} °C\n"
                        f"• Fan: {'ON' if last.get('fan_state') else 'OFF'} | Buzzer: {'ON' if last.get('buzzer_state') else 'OFF'}"
                    )
                elif low.startswith("/cooking"):
                    arg = text[8:].strip().lower()
                    if arg in ("off", "stop", "0"):
                        reply = ai.stop_cooking_mode()
                    else:
                        mins = int(arg) if arg.isdigit() else 15
                        reply = ai.start_cooking_mode(mins)
                elif low.startswith("/schedule"):
                    arg = text[9:].strip()
                    if not arg or arg.lower() == "list":
                        reply = (
                            f"⏱ [Active Schedules]\n{ai.list_tasks_text()}\n\n"
                            "Examples:\n"
                            "• /schedule bật quạt 5s rồi tắt 2s rồi bật lại 3s\n"
                            "• /schedule sau 30 giây tắt quạt\n"
                            "• /schedule clear"
                        )
                    elif arg.lower() in ("clear", "stop", "cancel", "off"):
                        n = ai.cancel_all_tasks()
                        reply = f"🛑 Cancelled {n} active task(s)."
                    else:
                        reply = ai.handle_user_command(f"Schedule / run sequence: {arg}")
                elif low.startswith("/report"):
                    reply = ai.build_report()
                else:
                    prompt = text[3:].strip() if low.startswith("/ai ") else text
                    reply = ai.handle_user_command(prompt)
                ai._send_telegram(reply)
        except Exception as e:
            logging.warning("Telegram poll error: %s", e)
            time.sleep(3)


def main():
    global source
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["mock", "serial"], default="serial")
    ap.add_argument("--scenario", default="normal")
    args = ap.parse_args()

    if args.source == "mock":
        from src.mock import MockSource
        source = MockSource(args.scenario)
    else:
        from src.serialSrc import SerialSource
        source = SerialSource(config.SERIAL_PORT, config.BAUDRATE)

    if not config.ACCESS_TOKEN:
        raise SystemExit('Missing token: $env:COREIOT_TOKEN="..."')

    ai = AIAgent(send_command)
    cloud = CloudClient(on_rpc=send_command)
    cloud.connect()
    threading.Thread(target=reader, daemon=True).start()
    threading.Thread(target=publisher, args=(cloud, ai), daemon=True).start()
    threading.Thread(target=telegram_bot_loop, args=(ai,), daemon=True).start()

    HTML = """<!doctype html><html><body style="font-family:sans-serif;max-width:480px;margin:40px auto">
    <h3>Kitchen AI Assistant (Gemini)</h3>
    <input id=q style="width:75%;padding:8px" placeholder="e.g. turn on the fan / mute buzzer" onkeydown="if(event.key==='Enter')send()">
    <button onclick="send()" style="padding:8px 14px">Send</button>
    <p id=r style="margin-top:16px;color:#333"></p>
    <script>
    async function send(){
      let t=document.getElementById('q').value; if(!t)return;
      document.getElementById('r').innerText='Thinking...';
      let res=await fetch('/ask?q='+encodeURIComponent(t));
      document.getElementById('r').innerText=await res.text();
    }
    </script></body></html>"""

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a): pass
        def do_GET(self):
            if self.path.startswith("/ask"):
                q_str = urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query).get("q", [""])[0]
                try:
                    ans = ai.handle_user_command(q_str)
                except Exception as e:
                    ans = f"Error: {e}"
                body = ans.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/plain; charset=utf-8")
            else:
                body = HTML.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            self.wfile.write(body)

    srv = HTTPServer(("127.0.0.1", 8000), Handler)
    logging.info("AI Assistant UI running at: http://127.0.0.1:8000")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        srv.shutdown()
        cloud.stop()


if __name__ == "__main__":
    main()

