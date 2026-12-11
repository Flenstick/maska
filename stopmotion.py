"""Локальный HTTP-сервер пульта Stop Motion для Маски.

Слушает локальную сеть (Wi-Fi), чтобы Android-приложение (или браузер) могло:
- мгновенно снять новый стоп-кадр (POST/GET /capture);
- включить/выключить режим стоп-кадра (POST/GET /toggle, /mode?on=1|0);
- получить статус (GET /status) и превью текущего замороженного кадра (GET /frame.jpg).
"""

import json
import socket
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

DEFAULT_PORT = 17890

WEB_REMOTE = """<!doctype html>
<html lang="ru"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1,user-scalable=no">
<title>Маска — Стоп-кадр</title>
<style>
*{box-sizing:border-box;-webkit-tap-highlight-color:transparent}
body{margin:0;background:#111318;color:#eef1f6;font-family:system-ui,sans-serif;
display:flex;flex-direction:column;height:100dvh;padding:16px;gap:14px}
.top{display:flex;align-items:center;justify-content:space-between;gap:10px}
.badge{padding:6px 12px;border-radius:999px;font-size:13px;font-weight:600;background:#1d222c}
.badge.on{background:#2d1f3d;color:#c79bff}
.preview{flex:0 0 auto;width:100%;aspect-ratio:16/9;background:#181c24;border-radius:14px;
overflow:hidden;display:flex;align-items:center;justify-content:center;border:1px solid #262c38}
.preview img{width:100%;height:100%;object-fit:contain;display:none}
.capture{flex:1;border:none;border-radius:22px;background:#7c4dff;color:#fff;font-size:28px;
font-weight:800;letter-spacing:.5px;cursor:pointer;active:scale(.98)}
.capture:active{background:#6534e8;transform:scale(.98)}
.row{display:flex;gap:10px}
.btn{flex:1;padding:15px;border:1px solid #2c3342;border-radius:14px;background:#1a1f29;
color:#eef1f6;font-size:16px;font-weight:600}
</style></head><body>
<div class="top"><strong>Маска — Пульт</strong><span id="st" class="badge">…</span></div>
<div class="preview"><img id="img"><span id="empty" style="color:#6c768a">Нет стоп-кадра</span></div>
<button class="capture" id="cap">СНЯТЬ КАДР</button>
<div class="row"><button class="btn" id="tog">Вкл / Выкл Stop Motion</button></div>
<script>
const st=document.getElementById('st'),img=document.getElementById('img'),emp=document.getElementById('empty');
function upd(d){
  st.textContent=d.enabled?('STOP MOTION · #'+d.frames_taken):'ЖИВАЯ КАМЕРА';
  st.className='badge'+(d.enabled?' on':'');
  if(d.has_frame){img.src='/frame.jpg?t='+Date.now();img.style.display='block';emp.style.display='none';}
}
async function call(u){const r=await fetch(u,{method:'POST'});upd(await r.json());}
document.getElementById('cap').onclick=()=>call('/capture');
document.getElementById('tog').onclick=()=>call('/toggle');
fetch('/status').then(r=>r.json()).then(upd);
</script></body></html>
"""


def local_ip():
    """Локальный IP в Wi-Fi/LAN сети (без отправки трафика наружу)."""
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            s.connect(("8.8.8.8", 80))
            return s.getsockname()[0]
        finally:
            s.close()
    except OSError:
        return "127.0.0.1"


class StopMotionServer:
    """Фоновый HTTP-сервер для управления Stop Motion с телефона."""

    def __init__(self, on_capture, on_set_enabled, get_status, get_frame_jpg, port=DEFAULT_PORT):
        self.on_capture = on_capture
        self.on_set_enabled = on_set_enabled
        self.get_status = get_status
        self.get_frame_jpg = get_frame_jpg
        self.port = port
        self._httpd = None
        self._thread = None

    def start(self):
        parent = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, fmt, *args):
                pass  # не засоряем stdout

            def _send_json(self, data, code=200):
                raw = json.dumps(data, ensure_ascii=False).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.send_header("Access-Control-Allow-Origin", "*")
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(raw)

            def _send_bytes(self, raw, ctype, code=200):
                self.send_response(code)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(raw)))
                self.send_header("Access-Control-Allow-Origin", "*")
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(raw)

            def _handle(self):
                parsed = urlparse(self.path)
                path = parsed.path
                qs = parse_qs(parsed.query)

                if path == "/" or path == "/index.html":
                    self._send_bytes(WEB_REMOTE.encode("utf-8"), "text/html; charset=utf-8")
                    return
                if path == "/status":
                    st = parent.get_status()
                    st["port"] = parent.port
                    st["host"] = local_ip()
                    self._send_json(st)
                    return
                if path == "/capture":
                    st = parent.on_capture()
                    st["port"] = parent.port
                    self._send_json(st)
                    return
                if path == "/toggle":
                    cur = parent.get_status().get("enabled", False)
                    st = parent.on_set_enabled(not cur)
                    st["port"] = parent.port
                    self._send_json(st)
                    return
                if path == "/mode":
                    val = (qs.get("on") or ["1"])[0].lower() in ("1", "true", "on", "yes")
                    st = parent.on_set_enabled(val)
                    st["port"] = parent.port
                    self._send_json(st)
                    return
                if path == "/frame.jpg":
                    jpg = parent.get_frame_jpg()
                    if not jpg:
                        self._send_bytes(b"", "image/jpeg", 204)
                    else:
                        self._send_bytes(jpg, "image/jpeg", 200)
                    return
                self._send_json({"error": "not found"}, 404)

            def do_GET(self):
                self._handle()

            def do_POST(self):
                # дочитываем тело, если есть, чтобы соединение не рвалось
                length = int(self.headers.get("Content-Length", "0") or "0")
                if length > 0:
                    self.rfile.read(min(length, 65536))
                self._handle()

            def do_OPTIONS(self):
                self.send_response(204)
                self.send_header("Access-Control-Allow-Origin", "*")
                self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
                self.end_headers()

        for p in range(self.port, self.port + 10):
            try:
                self._httpd = ThreadingHTTPServer(("0.0.0.0", p), Handler)
                self._httpd.daemon_threads = True
                self.port = p
                break
            except OSError:
                continue
        if self._httpd is None:
            return False
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True, name="StopMotionHTTP")
        self._thread.start()
        return True

    def stop(self):
        if self._httpd is not None:
            try:
                self._httpd.shutdown()
                self._httpd.server_close()
            except Exception:
                pass
            self._httpd = None

    @property
    def address(self):
        return f"{local_ip()}:{self.port}"
