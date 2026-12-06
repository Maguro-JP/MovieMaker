"""localhost サーバーと画面。指示を入れると工程を見ながら動画が出来る。

起動: python -m moviemaker.server （http://127.0.0.1:8771/）
"""
from __future__ import annotations

import base64
import json
import math
import os
import re
import threading
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from . import pipeline
from .pipeline import make_animation
from .pngcodec import read_png, write_png
from .provider import load_source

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
.kfrow{display:flex;align-items:center;gap:.5em;margin:.3em 0}
.segrow{margin:.2em 0 .2em 2em;color:#555}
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
<hr>
<h2>手動で作る</h2>
<p>PNG を複数選ぶと、選んだ並び順がそのままキーフレームになります。
動画の大きさは最初の画像の実寸になります。</p>
<label>キーフレーム（PNG・複数選択）</label>
<input type="file" id="mfiles" accept="image/png" multiple>
<label>区間の長さ（秒・一括） <input type="number" id="msec" value="1" min="0.1" step="0.1"></label>
<label>fps <input type="number" id="mfps" value="24" min="6" max="30"></label>
<button id="mgo">手動で動画を作る</button>
<div id="stages"></div><div id="keys"></div><div id="movie"></div>
<div id="edit" style="display:none">
<h2>編集</h2>
<p>キーフレームの並べ替え・削除・追加と、区間ごとの秒数とつなぎ方を
変えて、動画を作り直せます。</p>
<div id="editlist"></div>
<label>キーフレームを追加（PNG・複数選択。末尾に付きます）</label>
<input type="file" id="addfiles" accept="image/png" multiple>
<button id="addbtn">追加する</button>
<button id="render">再書き出し</button>
<div id="editmsg"></div>
</div>
<script>
const $=id=>document.getElementById(id);
let curJob=null,keyNames=[],segCfg=[];
const readURL=f=>new Promise(res=>{const r=new FileReader();
  r.onload=()=>res(r.result); r.readAsDataURL(f);});
const readSegs=()=>{segCfg=[...document.querySelectorAll(".segrow")].map(row=>({
  seconds:+row.querySelector(".seg-sec").value,
  transition:row.querySelector(".seg-tr").value}));};
function showResult(data,defaultSec){
  $("stages").innerHTML=data.stages.map(s=>
    `<div class="stage"><b>${s.name}</b>: ${s.detail}</div>`).join("");
  $("keys").innerHTML="<h3>キーフレーム</h3>"+data.keyframes.map(u=>
    `<img class="kf" src="${u}">`).join("");
  $("movie").innerHTML=`<video controls src="${data.video}"></video>`;
  curJob=data.job;
  keyNames=data.keyframes.map(u=>u.split("/").pop());
  if(segCfg.length!==Math.max(0,keyNames.length-1))
    segCfg=Array.from({length:Math.max(0,keyNames.length-1)},
      ()=>({seconds:defaultSec,transition:"inbetween"}));
  $("edit").style.display="block"; $("editmsg").textContent="";
  renderEdit();
}
function renderEdit(){
  const box=$("editlist"); box.innerHTML="";
  keyNames.forEach((name,i)=>{
    const row=document.createElement("div"); row.className="kfrow";
    row.innerHTML=`<img class="kf" src="/out/${curJob}/${name}"><span>${name}</span>`;
    const up=document.createElement("button"); up.textContent="↑";
    up.onclick=()=>{readSegs(); if(i>0){[keyNames[i-1],keyNames[i]]=[keyNames[i],keyNames[i-1]]; renderEdit();}};
    const down=document.createElement("button"); down.textContent="↓";
    down.onclick=()=>{readSegs(); if(i<keyNames.length-1){[keyNames[i+1],keyNames[i]]=[keyNames[i],keyNames[i+1]]; renderEdit();}};
    const del=document.createElement("button"); del.textContent="削除";
    del.onclick=()=>{readSegs(); keyNames.splice(i,1);
      segCfg=segCfg.slice(0,Math.max(0,keyNames.length-1)); renderEdit();};
    row.append(up,down,del); box.append(row);
    if(i<keyNames.length-1){
      const seg=segCfg[i]||{seconds:1,transition:"inbetween"};
      const srow=document.createElement("div"); srow.className="segrow";
      srow.innerHTML=`↓ 区間: <input type="number" class="seg-sec" value="${seg.seconds}" min="0.1" step="0.1" style="width:5em"> 秒
        <select class="seg-tr">
          <option value="inbetween"${seg.transition==="inbetween"?" selected":""}>補完</option>
          <option value="dissolve"${seg.transition==="dissolve"?" selected":""}>ディゾルブ</option>
          <option value="cut"${seg.transition==="cut"?" selected":""}>カット</option>
        </select>`;
      box.append(srow);
    }
  });
}
async function post(path,body){
  const resp=await fetch(path,{method:"POST",
    headers:{"Content-Type":"application/json"},body:JSON.stringify(body)});
  return [resp,await resp.json()];
}
$("go").onclick=async()=>{
  $("stages").innerHTML="作成中…"; $("keys").innerHTML=""; $("movie").innerHTML="";
  const body={instruction:$("inst").value,seconds:+$("sec").value,fps:+$("fps").value};
  const f=$("src").files[0];
  if(f){body.source_data_url=await readURL(f);}
  const [resp,data]=await post("/api/make",body);
  if(!resp.ok){$("stages").textContent="失敗: "+(data.error||resp.status);return;}
  segCfg=[]; showResult(data,1);
};
$("mgo").onclick=async()=>{
  const files=[...$("mfiles").files];
  if(files.length<2){$("stages").textContent="失敗: キーフレームは 2 枚以上選んでください";return;}
  $("stages").innerHTML="作成中…"; $("keys").innerHTML=""; $("movie").innerHTML="";
  const frames=[]; for(const f of files){frames.push(await readURL(f));}
  const [resp,data]=await post("/api/manual",
    {frames:frames,fps:+$("mfps").value,segment_seconds:+$("msec").value});
  if(!resp.ok){$("stages").textContent="失敗: "+(data.error||resp.status);return;}
  segCfg=[]; showResult(data,+$("msec").value);
};
$("addbtn").onclick=async()=>{
  const files=[...$("addfiles").files];
  if(!curJob||!files.length)return;
  const frames=[]; for(const f of files){frames.push(await readURL(f));}
  const [resp,data]=await post("/api/addframes",{job:curJob,frames:frames});
  if(!resp.ok){$("editmsg").textContent="失敗: "+(data.error||resp.status);return;}
  readSegs(); keyNames.push(...data.frames);
  while(segCfg.length<keyNames.length-1)segCfg.push({seconds:1,transition:"inbetween"});
  $("addfiles").value=""; renderEdit();
};
$("render").onclick=async()=>{
  if(keyNames.length<2){$("editmsg").textContent="失敗: キーフレームは 2 枚以上必要です";return;}
  readSegs(); $("editmsg").textContent="再書き出し中…";
  const [resp,data]=await post("/api/render",
    {job:curJob,frames:keyNames,segments:segCfg});
  if(!resp.ok){$("editmsg").textContent="失敗: "+(data.error||resp.status);return;}
  showResult(data,1); $("editmsg").textContent="再書き出ししました";
};
</script></body></html>"""


def _as_number(req: dict, key: str, default, cast):
    """数値の項目を取り出す。形が違えば TypeError でなく ValueError にする。"""
    value = req.get(key, default)
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        raise ValueError(f"{key} は数で送ってください")
    try:
        return cast(value)
    except (TypeError, ValueError):
        raise ValueError(f"{key} は数で送ってください") from None


def _job_dir() -> tuple[str, str]:
    with _lock:
        _counter[0] += 1
        job = f"job{_counter[0]:04d}"
    path = os.path.join(OUT_DIR, job)
    os.makedirs(path, exist_ok=True)
    return job, path


def _decode_data_url(value: object, what: str = "元絵") -> bytes:
    """data URL をバイト列に戻す。形が違えば ValueError。"""
    if not isinstance(value, str) or "," not in value:
        raise ValueError(f"{what}のデータの形式が違います（data URL で送ってください）")
    return base64.b64decode(value.split(",", 1)[1], validate=True)


def _existing_job(job: object) -> str:
    """既にあるジョブのフォルダを返す。名前の形と存在を確かめる。"""
    if not isinstance(job, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", job):
        raise ValueError("ジョブの名前が違います")
    path = os.path.join(OUT_DIR, job)
    if not os.path.isdir(path):
        raise ValueError(f"ジョブが見つかりません: {job}")
    return path


def _job_frame_path(job_path: str, name: object) -> tuple[str, str]:
    """キーフレームの名前を、ジョブフォルダ内のパスに直す。

    atelier._stage_path と同じ流儀で、絶対パスと ../ でフォルダの外を
    指す名前は弾く。(フォルダ内の相対名, 実パス) を返す。
    """
    if not isinstance(name, str) or not name:
        raise ValueError("キーフレームの名前が違います")
    if os.path.isabs(name):
        raise ValueError(f"キーフレームはジョブフォルダの中の名前で指定してください: {name}")
    rel = os.path.normpath(name)
    if rel == ".." or rel.startswith(".." + os.sep):
        raise ValueError(f"キーフレームがジョブフォルダの外を指しています: {name}")
    path = os.path.join(job_path, rel)
    if not os.path.isfile(path):
        raise ValueError(f"キーフレームが見つかりません: {name}")
    return rel, path


def _positive_seconds(value: object, what: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{what}は数で送ってください")
    out = float(value)
    if not math.isfinite(out) or out <= 0:
        raise ValueError(f"{what}は正の数で指定してください")
    return out


def _segment_seconds(value: object, count: int) -> list[float] | None:
    """手動モードの segment_seconds を区間ごとの並びに直す。

    省略時は None（pipeline の既定＝各 1.0 秒）。数が 1 つなら全区間に
    その値、並びなら区間ごとに読む。
    """
    if value is None:
        return None
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return [_positive_seconds(value, "segment_seconds")] * count
    if isinstance(value, list):
        if len(value) != count:
            raise ValueError(f"区間の秒数は {count} 個必要です")
        return [_positive_seconds(v, "segment_seconds") for v in value]
    raise ValueError("segment_seconds は数か、区間ごとの数の並びで送ってください")


_TRANSITIONS = ("inbetween", "dissolve", "cut")


def _segments(value: object, count: int) -> tuple[list[float] | None, list[str] | None]:
    """再書き出しの segments を (秒数の並び, つなぎ方の並び) に直す。"""
    if value is None:
        return None, None
    if not isinstance(value, list) or len(value) != count:
        raise ValueError(f"区間の設定は {count} 個必要です")
    seconds: list[float] = []
    transitions: list[str] = []
    for seg in value:
        if not isinstance(seg, dict):
            raise ValueError("区間の設定は {seconds, transition} の形で送ってください")
        seconds.append(_positive_seconds(seg.get("seconds"), "区間の秒数"))
        transition = seg.get("transition", "inbetween")
        if transition not in _TRANSITIONS:
            raise ValueError(
                f"つなぎ方が違います: {transition}（inbetween / dissolve / cut のいずれか）")
        transitions.append(transition)
    return seconds, transitions


def _job_fps(req: dict, job_path: str) -> int:
    """再書き出しの fps。依頼にあればそれ、無ければ作成時に保存した値。"""
    if "fps" in req:
        fps = _as_number(req, "fps", 24, int)
    else:
        fps = 24
        meta_path = os.path.join(job_path, "job.json")
        if os.path.isfile(meta_path):
            try:
                with open(meta_path, encoding="utf-8") as fh:
                    saved = json.load(fh).get("fps")
                if isinstance(saved, int) and not isinstance(saved, bool) and saved > 0:
                    fps = saved
            except (OSError, ValueError):
                pass
    if fps <= 0:
        raise ValueError("fps は正の数で指定してください")
    return fps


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
        path = urllib.parse.urlsplit(self.path).path
        if path == "/":
            self._send(200, _PAGE.encode("utf-8"), "text/html; charset=utf-8")
            return
        m = re.fullmatch(r"/out/([A-Za-z0-9_-]+)/([A-Za-z0-9_.-]+)", path)
        if m:
            path = os.path.join(OUT_DIR, m.group(1), m.group(2))
            if os.path.isfile(path):
                ctype = "video/mp4" if path.endswith(".mp4") else "image/png"
                with open(path, "rb") as fh:
                    self._send(200, fh.read(), ctype)
                return
        self._send(404, b"not found", "text/plain")

    def _send_json(self, code: int, body: dict) -> None:
        self._send(code, json.dumps(body, ensure_ascii=False).encode("utf-8"),
                   "application/json; charset=utf-8")

    def _respond_result(self, job: str, path: str, result,
                        key_names: list[str] | None = None) -> None:
        """生成結果を /api/make と同じ形の JSON で返す。

        key_names が None のときは結果のキーフレームを kf{i}.png に書く。
        再書き出しでは、並び替えた保存済みファイルの名前がそのまま入る。
        """
        if key_names is None:
            key_names = []
            for i, fr in enumerate(result.keyframes):
                name = f"kf{i}.png"
                write_png(os.path.join(path, name), fr.width, fr.height, bytes(fr.data))
                key_names.append(name)
        thumb_name = "thumbnail.png"
        write_png(os.path.join(path, thumb_name), result.thumbnail.width,
                  result.thumbnail.height, bytes(result.thumbnail.data))
        with open(os.path.join(path, "job.json"), "w", encoding="utf-8") as fh:
            json.dump({"fps": result.fps}, fh)
        self._send_json(200, {
            "job": job,
            "video": f"/out/{job}/video.mp4",
            "thumbnail": f"/out/{job}/{thumb_name}",
            "keyframes": [f"/out/{job}/{name}" for name in key_names],
            "total_frames": result.total_frames,
            "stages": [{"name": s.name, "detail": s.detail} for s in result.stages],
        })

    def do_POST(self) -> None:
        handlers = {
            "/api/make": self._handle_make,
            "/api/manual": self._handle_manual,
            "/api/render": self._handle_render,
            "/api/addframes": self._handle_addframes,
        }
        handler = handlers.get(urllib.parse.urlsplit(self.path).path)
        if handler is None:
            self._send(404, b"not found", "text/plain")
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            req = json.loads(self.rfile.read(length) or b"{}")
            if not isinstance(req, dict):
                raise ValueError("依頼は JSON のオブジェクトで送ってください")
            handler(req)
        except (ValueError, RuntimeError) as exc:
            self._send_json(400, {"error": str(exc)})

    def _handle_make(self, req: dict) -> None:
        instruction = req.get("instruction", "")
        if not isinstance(instruction, str):
            raise ValueError("指示は文字列で送ってください")
        job, path = _job_dir()
        source_path = None
        data_url = req.get("source_data_url")
        if data_url:
            raw = _decode_data_url(data_url)
            source_path = os.path.join(path, "source.png")
            with open(source_path, "wb") as fh:
                fh.write(raw)
        video_path = os.path.join(path, "video.mp4")
        result = make_animation(
            instruction, video_path, source_path=source_path,
            seconds=_as_number(req, "seconds", 4, float),
            fps=_as_number(req, "fps", 24, int),
            width=_as_number(req, "width", 320, int),
            height=_as_number(req, "height", 240, int),
            keyframe_count=_as_number(req, "keyframes", 3, int))
        self._respond_result(job, path, result)

    def _handle_manual(self, req: dict) -> None:
        """手動モード。アップロードした PNG の並びがキーフレームになる。"""
        data_urls = req.get("frames")
        if not isinstance(data_urls, list) or len(data_urls) < 2:
            raise ValueError("キーフレームは 2 枚以上必要です")
        fps = _as_number(req, "fps", 24, int)
        if fps <= 0:
            raise ValueError("fps は正の数で指定してください")
        job, path = _job_dir()
        paths = []
        for i, data_url in enumerate(data_urls):
            raw = _decode_data_url(data_url, "キーフレーム")
            frame_path = os.path.join(path, f"kf{i}.png")
            with open(frame_path, "wb") as fh:
                fh.write(raw)
            paths.append(frame_path)
        width, height, _rgb = read_png(paths[0])
        if width % 2 or height % 2:
            raise ValueError(
                f"最初の画像の大きさが {width}x{height} で、幅と高さが偶数でないため"
                "動画にできません（偶数の大きさの画像を使ってください）")
        frames = [load_source(p, width, height) for p in paths]
        segment_seconds = _segment_seconds(req.get("segment_seconds"), len(frames) - 1)
        result = pipeline.make_from_keyframes(
            frames, os.path.join(path, "video.mp4"),
            fps=fps, segment_seconds=segment_seconds)
        self._respond_result(job, path, result)

    def _handle_render(self, req: dict) -> None:
        """編集したキーフレーム列で、同じジョブの video.mp4 を作り直す。"""
        job = req.get("job")
        path = _existing_job(job)
        names = req.get("frames")
        if not isinstance(names, list) or len(names) < 2:
            raise ValueError("キーフレームは 2 枚以上必要です")
        rels: list[str] = []
        paths: list[str] = []
        for name in names:
            rel, frame_path = _job_frame_path(path, name)
            rels.append(rel)
            paths.append(frame_path)
        width, height, _rgb = read_png(paths[0])
        if width % 2 or height % 2:
            raise ValueError(
                f"キーフレームの大きさが {width}x{height} で、幅と高さが偶数でないため"
                "動画にできません")
        frames = [load_source(p, width, height) for p in paths]
        segment_seconds, transitions = _segments(req.get("segments"), len(frames) - 1)
        result = pipeline.make_from_keyframes(
            frames, os.path.join(path, "video.mp4"),
            fps=_job_fps(req, path),
            segment_seconds=segment_seconds, transitions=transitions)
        self._respond_result(job, path, result,
                             key_names=[rel.replace(os.sep, "/") for rel in rels])

    def _handle_addframes(self, req: dict) -> None:
        """キーフレームを追加アップロードし、保存したファイル名の列を返す。"""
        job = req.get("job")
        path = _existing_job(job)
        data_urls = req.get("frames")
        if not isinstance(data_urls, list) or not data_urls:
            raise ValueError("追加するキーフレームがありません")
        used = []
        for name in os.listdir(path):
            m = re.fullmatch(r"kf(\d+)\.png", name)
            if m:
                used.append(int(m.group(1)))
        nxt = max(used) + 1 if used else 0
        names = []
        for data_url in data_urls:
            raw = _decode_data_url(data_url, "キーフレーム")
            name = f"kf{nxt}.png"
            nxt += 1
            frame_path = os.path.join(path, name)
            with open(frame_path, "wb") as fh:
                fh.write(raw)
            try:
                read_png(frame_path)
            except ValueError:
                os.remove(frame_path)
                raise
            names.append(name)
        self._send_json(200, {"job": job, "frames": names})


def make_server(port: int = PORT) -> ThreadingHTTPServer:
    os.makedirs(OUT_DIR, exist_ok=True)
    return ThreadingHTTPServer(("127.0.0.1", port), Handler)


def main() -> None:
    server = make_server()
    print(f"MovieMaker: http://127.0.0.1:{PORT}/")
    server.serve_forever()


if __name__ == "__main__":
    main()
