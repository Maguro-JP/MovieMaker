"""localhost サーバーと画面。指示を入れると工程を見ながら動画が出来る。

起動: python -m moviemaker.server （http://127.0.0.1:8771/）
"""
from __future__ import annotations

import base64
import json
import os
import re
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from .pipeline import make_animation
from .pngcodec import write_png

PORT = 8771
OUT_DIR = os.path.join(os.getcwd(), "moviemaker_outputs")
_lock = threading.Lock()
_counter = [0]

_PAGE = """<!DOCTYPE html>
<html lang="ja"><head><meta charset="utf-8"><title>MovieMaker</title>
<style>body{font-family:sans-serif;margin:2em auto;max-width:720px;padding:0 1em}
textarea{width:100%;height:4em}label{display:block;margin:.6em 0 .2em}
.stage{background:#f2f5f9;border-radius:6px;padding:.4em .8em;margin:.3em 0}
img.kf{width:160px;margin:.2em;border:1px solid #ccc}video{width:100%;margin-top:1em}
</style></head><body>
<h1>MovieMaker</h1>
<p>指示を入れると、サムネイル（元絵があればその絵）からキーフレームを決め、
間を補完して動画にします。</p>
<label>指示</label>
<textarea id="inst">青い空の下、赤いボールが左から右へ転がる</textarea>
<label>元絵（任意・PNG。あればその絵に合わせます）</label>
<input type="file" id="src" accept="image/png">
<label>長さ（秒） <input type="number" id="sec" value="4" min="1" max="12"></label>
<label>fps <input type="number" id="fps" value="24" min="6" max="30"></label>
<button id="go">動画を作る</button>
<div id="stages"></div><div id="keys"></div><div id="movie"></div>
<script>
const $=id=>document.getElementById(id);
$("go").onclick=async()=>{
  $("stages").innerHTML="作成中…"; $("keys").innerHTML=""; $("movie").innerHTML="";
  const body={instruction:$("inst").value,seconds:+$("sec").value,fps:+$("fps").value};
  const f=$("src").files[0];
  if(f){body.source_data_url=await new Promise(res=>{const r=new FileReader();
    r.onload=()=>res(r.result); r.readAsDataURL(f);});}
  const resp=await fetch("/api/make",{method:"POST",
    headers:{"Content-Type":"application/json"},body:JSON.stringify(body)});
  const data=await resp.json();
  if(!resp.ok){$("stages").textContent="失敗: "+(data.error||resp.status);return;}
  $("stages").innerHTML=data.stages.map(s=>
    `<div class="stage"><b>${s.name}</b>: ${s.detail}</div>`).join("");
  $("keys").innerHTML="<h3>キーフレーム</h3>"+data.keyframes.map(u=>
    `<img class="kf" src="${u}">`).join("");
  $("movie").innerHTML=`<video controls src="${data.video}"></video>`;
};
</script></body></html>"""


def _job_dir() -> tuple[str, str]:
    with _lock:
        _counter[0] += 1
        job = f"job{_counter[0]:04d}"
    path = os.path.join(OUT_DIR, job)
    os.makedirs(path, exist_ok=True)
    return job, path


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):  # 静かにする
        pass

    def _send(self, code: int, body: bytes, ctype: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        if self.path == "/":
            self._send(200, _PAGE.encode("utf-8"), "text/html; charset=utf-8")
            return
        m = re.fullmatch(r"/out/([A-Za-z0-9_-]+)/([A-Za-z0-9_.-]+)", self.path)
        if m:
            path = os.path.join(OUT_DIR, m.group(1), m.group(2))
            if os.path.isfile(path):
                ctype = "video/mp4" if path.endswith(".mp4") else "image/png"
                with open(path, "rb") as fh:
                    self._send(200, fh.read(), ctype)
                return
        self._send(404, b"not found", "text/plain")

    def do_POST(self) -> None:
        if self.path != "/api/make":
            self._send(404, b"not found", "text/plain")
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            req = json.loads(self.rfile.read(length) or b"{}")
            job, path = _job_dir()
            source_path = None
            data_url = req.get("source_data_url")
            if data_url:
                raw = base64.b64decode(data_url.split(",", 1)[1])
                source_path = os.path.join(path, "source.png")
                with open(source_path, "wb") as fh:
                    fh.write(raw)
            video_path = os.path.join(path, "video.mp4")
            result = make_animation(
                req.get("instruction", ""), video_path, source_path=source_path,
                seconds=float(req.get("seconds", 4)), fps=int(req.get("fps", 24)),
                width=int(req.get("width", 320)), height=int(req.get("height", 240)),
                keyframe_count=int(req.get("keyframes", 3)))
            key_urls = []
            for i, fr in enumerate(result.keyframes):
                name = f"kf{i}.png"
                write_png(os.path.join(path, name), fr.width, fr.height, bytes(fr.data))
                key_urls.append(f"/out/{job}/{name}")
            thumb_name = "thumbnail.png"
            write_png(os.path.join(path, thumb_name), result.thumbnail.width,
                      result.thumbnail.height, bytes(result.thumbnail.data))
            body = {
                "video": f"/out/{job}/video.mp4",
                "thumbnail": f"/out/{job}/{thumb_name}",
                "keyframes": key_urls,
                "total_frames": result.total_frames,
                "stages": [{"name": s.name, "detail": s.detail} for s in result.stages],
            }
            self._send(200, json.dumps(body, ensure_ascii=False).encode("utf-8"),
                       "application/json; charset=utf-8")
        except (ValueError, RuntimeError) as exc:
            self._send(400, json.dumps({"error": str(exc)}, ensure_ascii=False).encode("utf-8"),
                       "application/json; charset=utf-8")


def make_server(port: int = PORT) -> ThreadingHTTPServer:
    os.makedirs(OUT_DIR, exist_ok=True)
    return ThreadingHTTPServer(("127.0.0.1", port), Handler)


def main() -> None:
    server = make_server()
    print(f"MovieMaker: http://127.0.0.1:{PORT}/")
    server.serve_forever()


if __name__ == "__main__":
    main()
