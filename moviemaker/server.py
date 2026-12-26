"""localhost サーバーと画面。指示を入れると工程を見ながら動画が出来る。

起動: python -m moviemaker.server （http://127.0.0.1:8771/）

生成 AI（実モデル）で作る入口は /api/ai。モデル読み込みと生成に
時間がかかるので、依頼を受けたらジョブを返し、別スレッドで作る。
画面は /api/ai/status をポーリングして状態（段階・失敗の理由）を
表示し、出来たら通常の結果と同じ形で動画を受け取る。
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
from .pngcodec import read_png, read_png_bytes, write_png
from .provider import load_original_frames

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
<h2>生成 AI で作る</h2>
<p>上の指示（と元絵があればその絵）を、実モデルで生成したキーフレーム
から動画にします。モデルの読み込みと生成には時間がかかります。
torch / diffusers の入った環境でサーバーを起動している必要があります。</p>
<label>モデル（空なら既定のモデル） <input type="text" id="aimodel" size="44"
  placeholder="stable-diffusion-v1-5/stable-diffusion-v1-5"></label>
<label>プロンプトの上書き（空なら指示がそのままモデルへ渡ります）
<input type="text" id="aiprompt" size="44"></label>
<label>ネガティブプロンプト <input type="text" id="aineg" size="44"></label>
<label>seed <input type="number" id="aiseed" value="41"></label>
<label>ステップ数 <input type="number" id="aisteps" value="12" min="1"></label>
<label>キーフレームの枚数 <input type="number" id="aikeys" value="3" min="2"></label>
<button id="aigo">生成 AI で動画を作る</button>
<div id="aistatus"></div>
<hr>
<h2>手動で作る</h2>
<p>PNG を複数選ぶと、選んだ並び順がそのままキーフレームになります。
元画像は拡大・縮小せず、すべて収まる大きさまで外側だけ補います。</p>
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
const escHtml=s=>String(s).replace(/[&<>"']/g,c=>(
  {"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
function showResult(data,defaultSec){
  $("stages").innerHTML=data.stages.map(s=>
    `<div class="stage"><b>${s.name}</b>: ${s.detail}</div>`).join("");
  // 生成 AI の結果には生成記録（実際にモデルへ渡した条件）が付く。
  // 応答に含まれているのに画面へ出していないと、利用者は生成条件を
  // 確かめられないので、工程表示の下にそのまま並べる。
  if(data.records&&data.records.length){
    $("stages").innerHTML+=data.records.map(r=>
      `<div class="stage"><b>生成記録</b>: ${escHtml(r.stage)} ${r.index} / `+
      `${escHtml(r.model)} / seed ${r.seed} / steps ${r.steps} / `+
      `生成 ${r.width}×${r.height} → 出力 ${r.output_width}×${r.output_height}`+
      (r.strength!==undefined?` / strength ${r.strength}`:"")+
      (r.shared_roles?` / ${escHtml(r.shared_roles.join("・"))}で兼用`:"")+
      `</div>`).join("");
  }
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
$("aigo").onclick=async()=>{
  $("aistatus").textContent="作成中…"; $("stages").innerHTML=""; $("keys").innerHTML=""; $("movie").innerHTML="";
  const body={instruction:$("inst").value,seconds:+$("sec").value,fps:+$("fps").value,
    model:$("aimodel").value||null,prompt:$("aiprompt").value||null,
    negative:$("aineg").value,seed:+$("aiseed").value,steps:+$("aisteps").value,
    keyframes:+$("aikeys").value};
  const f=$("src").files[0];
  if(f){body.source_data_url=await readURL(f);}
  const [resp,data]=await post("/api/ai",body);
  if(!resp.ok){$("aistatus").textContent="失敗: "+(data.error||resp.status);return;}
  const job=data.job;
  const timer=setInterval(async()=>{
    const r=await fetch("/api/ai/status?job="+encodeURIComponent(job));
    const st=await r.json();
    if(!r.ok){clearInterval(timer);
      $("aistatus").textContent="失敗: "+(st.error||r.status);return;}
    if(st.status==="running"){$("aistatus").textContent="作成中… "+st.phase;return;}
    clearInterval(timer);
    if(st.status==="error"){$("aistatus").textContent="失敗: "+st.error;return;}
    $("aistatus").textContent="完成しました";
    segCfg=[]; showResult(st.result,1);
  },1000);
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
    """data URL をバイト列に戻す。形が違えば ValueError。

    ここで確かめるのは data URL の形と base64 として正しいことだけで、
    画像として読めるかは確かめない（PNG の検証は read_png_bytes 側）。
    """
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


def _store_result(job: str, path: str, result,
                  key_names: list[str] | None = None) -> dict:
    """生成結果のファイルをジョブフォルダへ書き、応答の辞書を返す。

    同期の /api/make 等と、非同期の生成 AI ジョブ（/api/ai）の両方から
    使う。応答の形はどちらも同じ（video / thumbnail / keyframes /
    total_frames / stages）。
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
        json.dump({"fps": result.fps, "width": result.width, "height": result.height}, fh)
    return {
        "job": job,
        "video": f"/out/{job}/video.mp4",
        "thumbnail": f"/out/{job}/{thumb_name}",
        "keyframes": [f"/out/{job}/{name}" for name in key_names],
        "total_frames": result.total_frames,
        "stages": [{"name": s.name, "detail": s.detail} for s in result.stages],
    }


# 生成 AI ジョブの状態。job 名 → {status, phase, error, result}。
# status は running / done / error。重い生成を同時に走らせないよう、
# 実行中は 1 つだけに絞る（_ai_running が実行中の job 名）。
_ai_jobs: dict[str, dict] = {}
_ai_lock = threading.Lock()
_ai_running: str | None = None


class _PhaseProvider:
    """生成の段階をジョブの状態へ伝える透過ラッパー。

    pipeline は thumbnail → keyframes → 補完・書き出しの順に進むので、
    呼び出しの前後で段階の文を差し替える。name は内側のプロバイダの
    物をそのまま見せる（pipeline が atelier 判定に使うため）。
    """

    def __init__(self, inner, set_phase):
        self._inner = inner
        self._set_phase = set_phase

    @property
    def name(self):
        return getattr(self._inner, "name", "")

    def thumbnail(self, instruction, width, height, source):
        self._set_phase("基準の絵を生成しています")
        return self._inner.thumbnail(instruction, width, height, source)

    def keyframes(self, instruction, count, width, height, source):
        self._set_phase("キーフレームを生成しています")
        frames = self._inner.keyframes(instruction, count, width, height, source)
        self._set_phase("補完して動画にしています")
        return frames


def _run_ai_job(job: str, path: str, instruction: str,
                model: str | None, prompt: str | None, negative: str,
                seed: int, steps: int, source_path: str | None,
                seconds: float, fps: int, width: int, height: int,
                keyframes: int, gen_long_side: int | None = None,
                guidance_scale: float | None = None) -> None:
    """生成 AI ジョブの本体（別スレッド）。結果か失敗の理由を状態へ残す。

    失敗の文は ModelLoadError 等の例外の文をそのまま使う（画面が
    理由として表示する）。torch / diffusers の import は
    DiffusersProvider 側で生成時まで遅延される。
    """
    global _ai_running

    def set_phase(phase: str) -> None:
        with _ai_lock:
            if job in _ai_jobs:
                _ai_jobs[job]["phase"] = phase

    try:
        from .ai_provider import DiffusersProvider
        kwargs = {}
        if model:
            kwargs["model_id"] = model
        if gen_long_side is not None:
            kwargs["gen_long_side"] = gen_long_side
        if guidance_scale is not None:
            kwargs["guidance_scale"] = guidance_scale
        provider = DiffusersProvider(
            prompt=prompt, negative_prompt=negative, seed=seed,
            steps=steps, **kwargs)
        result = make_animation(
            instruction, os.path.join(path, "video.mp4"),
            source_path=source_path, seconds=seconds, fps=fps,
            width=width, height=height, keyframe_count=keyframes,
            provider=_PhaseProvider(provider, set_phase))
        payload = _store_result(job, path, result)
        payload["records"] = provider.records
        with _ai_lock:
            _ai_jobs[job].update(status="done", phase="完成しました",
                                 result=payload)
    except Exception as exc:  # ジョブの失敗は状態に残して画面へ返す
        with _ai_lock:
            _ai_jobs[job].update(status="error", phase="失敗しました",
                                 error=str(exc))
    finally:
        with _ai_lock:
            if _ai_running == job:
                _ai_running = None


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
        split = urllib.parse.urlsplit(self.path)
        path = split.path
        if path == "/":
            self._send(200, _PAGE.encode("utf-8"), "text/html; charset=utf-8")
            return
        if path == "/api/ai/status":
            query = urllib.parse.parse_qs(split.query)
            try:
                job = query.get("job", [None])[0]
                _existing_job(job)
                with _ai_lock:
                    state = _ai_jobs.get(job)
                    if state is None:
                        raise ValueError(f"生成 AI ジョブが見つかりません: {job}")
                    body = dict(state)
            except ValueError as exc:
                self._send_json(400, {"error": str(exc)})
                return
            self._send_json(200, body)
            return
        m = re.fullmatch(r"/out/([A-Za-z0-9_-]+)/([A-Za-z0-9_.-]+)", path)
        if m:
            path = os.path.join(OUT_DIR, m.group(1), m.group(2))
            if os.path.isfile(path):
                ctype = "video/mp4" if path.endswith(".mp4") else "image/png"
                with open(path, "rb") as fh:
                    body = fh.read()
                # 送るのは、ファイルを閉じてから。Windows では、送り終わるまで、できた物を消せなくなる
                self._send(200, body, ctype)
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
        self._send_json(200, _store_result(job, path, result, key_names))

    def do_POST(self) -> None:
        handlers = {
            "/api/make": self._handle_make,
            "/api/manual": self._handle_manual,
            "/api/render": self._handle_render,
            "/api/addframes": self._handle_addframes,
            "/api/ai": self._handle_ai,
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
        width = _as_number(req, "width", 320, int)
        height = _as_number(req, "height", 240, int)
        if source_path is not None and ("width" not in req
                                        or "height" not in req):
            # 元絵があるのに大きさが未指定なら、元絵の寸法のまま出す
            # （解像度の縮小は細部の最大の損失。第12班の実測）。
            native_w, native_h, _rgb = read_png(source_path)
            if "width" not in req:
                width = native_w
            if "height" not in req:
                height = native_h
        result = make_animation(
            instruction, video_path, source_path=source_path,
            seconds=_as_number(req, "seconds", 4, float),
            fps=_as_number(req, "fps", 24, int),
            width=width,
            height=height,
            keyframe_count=_as_number(req, "keyframes", 3, int))
        self._respond_result(job, path, result)

    def _handle_ai(self, req: dict) -> None:
        """生成 AI（実モデル）で作る。依頼を受けたらジョブを返し、
        生成は別スレッドで行う。状態は /api/ai/status で見る。"""
        global _ai_running
        instruction = req.get("instruction", "")
        if not isinstance(instruction, str):
            raise ValueError("指示は文字列で送ってください")
        model = req.get("model")
        if model is not None and not isinstance(model, str):
            raise ValueError("model は文字列で送ってください")
        prompt = req.get("prompt")
        if prompt is not None and not isinstance(prompt, str):
            raise ValueError("prompt は文字列で送ってください")
        # 題材プロファイルは、依頼で選ばれたときだけ生成の既定を
        # 差し替える（題材の自動判定はしない）。steps / negative の
        # 個別指定があればそちらが優先する。
        subject = req.get("subject")
        if subject is not None and not isinstance(subject, str):
            raise ValueError("subject は文字列で送ってください")
        profile = None
        if subject is not None:
            from .presets import resolve_subject_profile
            profile = resolve_subject_profile(subject)
        negative = req.get(
            "negative",
            profile["negative_prompt"] if profile is not None else "")
        if not isinstance(negative, str):
            raise ValueError("negative は文字列で送ってください")
        seconds = _as_number(req, "seconds", 4, float)
        fps = _as_number(req, "fps", 24, int)
        width = _as_number(req, "width", 320, int)
        height = _as_number(req, "height", 240, int)
        keyframes = _as_number(req, "keyframes", 3, int)
        seed = _as_number(req, "seed", 41, int)
        steps = _as_number(
            req, "steps", profile["steps"] if profile is not None else 12,
            int)
        if steps <= 0:
            raise ValueError("steps は正の数で指定してください")
        data_url = req.get("source_data_url")
        # 元絵のデコードと、画像として読めるかの検証は、ジョブ登録の
        # 前に済ませる。_decode_data_url が見るのは data URL の形と
        # base64 だけなので、壊れた PNG は read_png_bytes の検証で
        # ここで弾く。ここで失敗したらジョブ自体が無かったことに
        # なり、実行中扱いが残らない。
        raw_source = _decode_data_url(data_url) if data_url else None
        native_size = None
        if raw_source is not None:
            native_w, native_h, _rgb = read_png_bytes(raw_source)
            native_size = (native_w, native_h)
        with _ai_lock:
            if _ai_running is not None:
                raise ValueError(
                    "生成 AI の動画をすでに作成中です（終わってから次を頼んでください）")
            job, path = _job_dir()
            _ai_jobs[job] = {"job": job, "status": "running",
                             "phase": "モデルを読み込んでいます",
                             "error": None, "result": None}
            _ai_running = job
        try:
            source_path = None
            if raw_source is not None:
                source_path = os.path.join(path, "source.png")
                with open(source_path, "wb") as fh:
                    fh.write(raw_source)
                # 元絵があるのに大きさが未指定なら元寸を保つ
                # （_handle_make と同じ扱い）。
                if "width" not in req:
                    width = native_size[0]
                if "height" not in req:
                    height = native_size[1]
            thread_kwargs = {}
            if profile is not None:
                thread_kwargs = {
                    "gen_long_side": profile["gen_long_side"],
                    "guidance_scale": profile["guidance_scale"]}
            thread = threading.Thread(
                target=_run_ai_job,
                args=(job, path, instruction, model, prompt, negative,
                      seed, steps, source_path, seconds, fps, width, height,
                      keyframes),
                kwargs=thread_kwargs,
                daemon=True)
            thread.start()
        except Exception:
            # 登録の後に失敗したら、スレッド側の後始末（finally）は
            # まだ走っていないので、実行中扱いとジョブの登録を
            # ここで外してから失敗を返す。残すと、再起動するまで
            # /api/ai が全て「すでに作成中」で拒否されてしまう。
            with _ai_lock:
                if _ai_running == job:
                    _ai_running = None
                _ai_jobs.pop(job, None)
            raise
        self._send_json(200, {"job": job, "status": "running"})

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
        frames = load_original_frames(paths)
        segment_seconds = _segment_seconds(req.get("segment_seconds"), len(frames) - 1)
        result = pipeline.make_from_keyframes(
            frames, os.path.join(path, "video.mp4"),
            fps=fps, segment_seconds=segment_seconds, flicker_fix=False)
        self._respond_result(job, path, result,
                             key_names=[os.path.basename(p) for p in paths])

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
        # Later reordering/deleting frames must not shrink the established canvas.
        prior_width = prior_height = None
        try:
            with open(os.path.join(path, "job.json"), encoding="utf-8") as fh:
                prior = json.load(fh)
            if isinstance(prior, dict):
                w, h = prior.get("width"), prior.get("height")
                if type(w) is int and type(h) is int and w > 0 and h > 0:
                    prior_width, prior_height = w, h
        except (OSError, ValueError):
            pass
        frames = load_original_frames(paths, prior_width, prior_height)
        segment_seconds, transitions = _segments(req.get("segments"), len(frames) - 1)
        result = pipeline.make_from_keyframes(
            frames, os.path.join(path, "video.mp4"),
            fps=_job_fps(req, path),
            segment_seconds=segment_seconds, transitions=transitions, flicker_fix=False)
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
