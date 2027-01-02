"""MiniMax H3 を、配布元の有料のオンライン版で動かして動画を作る。GPU の無い PC でも、同じ質で作れるようにするための物。

使うのは、利用者が自分の API キーを入れ、値段を見て同意したときだけ。指示の文と、選んだ絵を MiniMax に送る。
お金のかかる依頼なので、作成の依頼は自動で送り直さない。受け付けられた依頼の番号は、すぐにこの PC に残し、途中で止まっても、
同じ依頼なら、新しく頼まずに、その続きを受け取る。

通信の形: https://platform.minimax.io/docs/api-reference/video-generation-v2-create （2027-01-02 に確かめた）
"""
import base64
from contextlib import contextmanager
from contextvars import ContextVar
import hashlib
import json
from pathlib import Path
import socket
import ssl
import tempfile
import threading
import time
import urllib.error
import urllib.request

from . import debuglog, kept_key, net_route, pc_memory

NAME = "MiniMax H3 オンライン"
ROOT = "https://api.minimax.io"
SITE = "https://platform.minimax.io"
KEY = "MINIMAX_API_KEY"
SHORTEST, SECONDS = 4, 15   # 1 回で頼める長さ（秒）
RATIOS = {"16:9": 16 / 9, "4:3": 4 / 3, "1:1": 1, "3:4": 3 / 4, "9:16": 9 / 16}
# 質の名前ごとの、モデル、解像度、1 秒の値段（ドルの 1000 分の 1）。480P もあるが、質の低い動画を作らせないために出さない。
# 値段は https://platform.minimax.io/docs/pricing/overview の 2027-01-02 の表
QUALITIES = {"きれい": ("MiniMax-H3", "768P", 80), "ふつう": ("MiniMax-H3-Lite", "768P", 40)}
PRICED = "2027-01-02"
ASK_EVERY = 10              # 秒。配布元の勧める間隔
GIVE_UP = 30 * 60           # 秒。これだけ待っても終わらなければ、番号を残して止める
KEEP = 6 * 24 * 3600        # 秒。配布元に聞けるのは 7 日まで
LARGEST = 2 * 1024 ** 3     # 受け取る動画の大きさの上限
TASKS = "minimax-tasks.json"
CHOICE = "minimax-cloud.json"  # 使うか、どの質で作るか
PICTURE_SIDE = {"768P": 768}  # 渡す絵の、短い方の長さ
SENT = "送ったあとなので、料金がかかっている場合があります。"


_NEVER_SENT = (ConnectionRefusedError, socket.gaierror, ssl.SSLCertVerificationError)  # 依頼を送る前の失敗だと、言い切れる物


class _Stay(urllib.request.HTTPRedirectHandler):
    """鍵を付けた要求を、別の相手へ送り直させない。"""
    def redirect_request(self, *args):
        return None


class _OnlyHttps(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if not _is_https(newurl):
            return None
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _is_https(url):
    return url.lower().startswith("https://")


def _open(request, *handlers, timeout):
    return urllib.request.build_opener(net_route.HTTPSHandler(), *handlers).open(request, timeout=timeout)


# --- 値段 --------------------------------------------------------------------------

def charged_seconds(seconds):
    """頼んだ長さに対して、料金のかかる長さ。4 秒より短い動画も、4 秒で頼んで切る。"""
    return max(SHORTEST, seconds)


def price(quality, lengths):
    """場面の長さの並び lengths を作る値段（ドル）。"""
    return sum(map(charged_seconds, lengths)) * QUALITIES[quality][2] / 1000


# --- 使うか、いくらまでか ---------------------------------------------------------------

def quality():
    """選んである質。オンライン版を使わないときは空。"""
    kept = pc_memory.read(CHOICE) or {}
    return kept["quality"] if kept.get("quality") in QUALITIES and kept_key.read(KEY) else ""


def choose(name):
    """質 name でオンライン版を使う。空なら使わない。"""
    if name:
        pc_memory.write(CHOICE, {"quality": name})
    else:
        pc_memory.forget(CHOICE)


def grown(size):
    """寸法 size を、選んである質の大きさにそろえる。もう大きい物と、オンライン版を使わないときは、そのまま。"""
    name = quality()
    if not name or min(size) >= (side := PICTURE_SIDE[QUALITIES[name][1]]):
        return size
    return tuple(round(length * side / min(size) / 2) * 2 for length in size)


class Budget:
    """利用者が、値段を見て「作る」を押した分（ドルの 1000 分の 1）。name は質、lengths は作る場面の長さの並び。"""

    def __init__(self, name, lengths):
        self.left = sum(map(charged_seconds, lengths)) * QUALITIES[name][2]
        self._counting = threading.Lock()

    def spend(self, cost):
        with self._counting:
            if cost > self.left:
                return False
            self.left -= cost
            return True


_budget = ContextVar("minimax_budget", default=None)


@contextmanager
def paying(budget):
    """この中で作る物の料金を、budget から払う。スレッドごとに分かれるので、同時に動くほかの作成には使われない。"""
    before = _budget.set(budget)
    try:
        yield
    finally:
        _budget.reset(before)


def _spend(body):
    """同意した分から、この依頼の分を引く。足りなければ、頼まずに止める。同意を聞かない入口が残っていても、料金がかからない。"""
    budget = _budget.get()
    if budget is None or not budget.spend(body["duration"] * next(
            row[2] for row in QUALITIES.values() if row[:2] == (body["model"], body["resolution"]))):
        raise ValueError("料金の確認が済んでいないので、MiniMax に頼みませんでした。もう一度作ると、料金を見せてから始めます。")


# --- 頼む --------------------------------------------------------------------------

def _ratio(size):
    width, height = size
    return min(RATIOS, key=lambda name: max(RATIOS[name] / (width / height), width / height / RATIOS[name]))


def _picture(data, role):
    return {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(data).decode("ascii")}, "role": role}


def order(prompt, seconds, size, quality, first=b"", last=b""):
    """作成の依頼の中身。first と last は、最初と最後のコマにする PNG。絵があれば、縦横の比は絵で決まる。"""
    if not prompt.strip():
        raise ValueError("作りたい動画の内容を書いてください。")
    if seconds > SECONDS:
        raise ValueError(f"{NAME} で 1 回に作れるのは、{SECONDS}秒までです。")
    model, resolution, _ = QUALITIES[quality]
    content = [{"type": "text", "text": prompt}]
    content += [_picture(data, role) for data, role in ((first, "first_frame"), (last, "last_frame")) if data]
    return {"model": model, "content": content, "resolution": resolution, "duration": charged_seconds(seconds),
            "ratio": "adaptive" if len(content) > 1 else _ratio(size), "generate_audio": False}


def _refused(exc):
    """断られた理由の文。断られた依頼には、料金はかからない。"""
    try:
        said = json.loads(exc.read(65536))["error"]["message"]
    except (OSError, ValueError, KeyError, TypeError):
        said = ""
    debuglog.write(f"{NAME} に断られました", f"{exc.code} {said}")
    return {400: "頼んだ内容が、オンライン版の決まりに合いませんでした。長さや資料絵を変えて、もう一度お試しください。",
            401: "API キーが違います。「設定」の「オンライン版の API キー…」で入れ直してください。",
            402: f"MiniMax の残高が足りません。{SITE} で残高を確かめてください。",
            403: f"この API キーでは使えません。{SITE} で、使えるモデルを確かめてください。",
            422: "指示の文か資料絵が、MiniMax の決まりに触れると判断されました。言い方か絵を変えて、もう一度お試しください。",
            429: "頼む回数の上限に当たりました。数分待って、もう一度お試しください。"}.get(
                exc.code, f"MiniMax の側で失敗しました（{exc.code}）。時間をおいて、もう一度お試しください。")


def _call(key, path, body=None):
    headers = {"Authorization": f"Bearer {key}", "Accept": "application/json"}
    data = None
    if body is not None:
        data, headers["Content-Type"] = json.dumps(body, ensure_ascii=False).encode("utf-8"), "application/json"
    with _open(urllib.request.Request(ROOT + path, data=data, headers=headers), _Stay(), timeout=120 if body else 30) as answer:
        return json.load(answer)


def _send(key, body):
    """作成を頼み、番号を返す。受け付けたか分からない失敗では、送り直さずに止める。"""
    try:
        task = _call(key, "/v2/video_generation", body)["task_id"]
    except urllib.error.HTTPError as exc:
        raise ValueError(_refused(exc)) from None
    except (OSError, ValueError, KeyError, TypeError) as exc:
        if isinstance(getattr(exc, "reason", None), _NEVER_SENT):
            raise ValueError("MiniMax につながりませんでした。インターネットの接続を確かめてください。料金はかかっていません。") from None
        raise ValueError(f"MiniMax の返事を受け取れませんでした。{SENT}{SITE} で、作成の記録を確かめてから、もう一度お試しください。") from None
    if not isinstance(task, str) or not (task.isascii() and task.isalnum()):
        raise ValueError(f"MiniMax の返事を読めませんでした。{SENT}")
    return task


def _wait(key, task, check, stage):
    """終わるまで 10 秒おきに聞き、できた動画の場所を返す。回線が切れても、番号があるので聞き直す。"""
    began = time.monotonic()
    asked = -ASK_EVERY
    while True:
        check()
        spent = time.monotonic() - began
        if spent > GIVE_UP:
            raise TimeoutError
        if spent - asked < ASK_EVERY:
            time.sleep(.1)
            continue
        asked = spent
        try:
            found = _call(key, f"/v2/query/video_generation/{task}")["task"]
            status = found["status"]
        except urllib.error.HTTPError as exc:
            if exc.code in (429,) or exc.code >= 500:
                continue
            raise ValueError(_refused(exc)) from None
        except (OSError, ValueError, KeyError, TypeError):
            stage(NAME, "MiniMax につながるのを待っています。")
            continue
        if status == "succeeded":
            return found["content"]["url"]
        if status in ("failed", "cancelled"):
            debuglog.write(f"{NAME} で作れませんでした", json.dumps(found.get("error"), ensure_ascii=False))
            raise LookupError("MiniMax の側で、動画を作れませんでした。指示の言い方を変えて、もう一度お試しください。")
        stage(NAME, ("順番を待っています" if status == "queued" else "MiniMax が作っています") + f"（{int(spent) // 60} 分 {int(spent) % 60} 秒）。")


def _fetch(url, target, check):
    """できた動画を受け取る。鍵は付けない。"""
    if not _is_https(url):
        raise ValueError("動画の置き場が https ではないので、受け取りませんでした。")
    with _open(urllib.request.Request(url), _OnlyHttps(), timeout=60) as source, open(target, "wb") as out:
        while chunk := source.read(1 << 20):
            check()
            out.write(chunk)
            if out.tell() > LARGEST:
                raise ValueError("届いた動画が大きすぎるので、受け取るのをやめました。")


# --- 受け付けられた依頼を覚える --------------------------------------------------------

def _mark(body):
    """同じ依頼の印。鍵は入れない。

    シードは MiniMax に渡らないので、印にも入れない。アプリを開き直して同じ文を送ると、シードは替わる。
    入れると、受け取っていない動画を見つけられずに、2 回目の料金がかかる。"""
    return hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()


def _tasks():
    now = time.time()
    return {mark: kept for mark, kept in (pc_memory.read(TASKS) or {}).items()
            if isinstance(kept, list) and len(kept) == 2 and now - kept[1] < KEEP}


def _remember(mark, task):
    pc_memory.write(TASKS, {**_tasks(), mark: [task, time.time()]}, lasting=True)


def _forget(mark):
    left = _tasks()
    left.pop(mark, None)
    pc_memory.write(TASKS, left, lasting=True)


def make(key, body, target, check, stage):
    """body の動画を target に受け取る。前に同じ依頼が受け付けられていれば、新しく頼まずに、それを待つ。"""
    if not key:
        raise ValueError("MiniMax の API キーが入っていません。")
    mark = _mark(body)
    task = _tasks().get(mark, [""])[0]
    if task:
        stage(NAME, "前に頼んだ動画の続きを受け取っています。")
    else:
        check()
        _spend(body)
        stage(NAME, "MiniMax に頼んでいます。")
        task = _send(key, body)
        _remember(mark, task)
    try:
        url = _wait(key, task, check, stage)
    except LookupError as exc:
        _forget(mark)
        raise RuntimeError(str(exc)) from None
    except TimeoutError:
        raise RuntimeError("MiniMax での作成が、まだ終わりません。もう一度同じ内容で作ると、頼み直さずに、続きから受け取ります。") from None
    stage(NAME, "できた動画を受け取っています。")
    for left in (2, 1, 0):
        try:
            _fetch(url, target, check)
            break
        except OSError as exc:
            debuglog.write(f"{NAME} の動画を受け取れませんでした", str(exc))
            if not left:
                raise RuntimeError("できた動画を受け取れませんでした。もう一度同じ内容で作ると、頼み直さずに、受け取り直します。") from exc
    _forget(mark)


def make_movie(req, destination, check, stage, preview=None, ending=""):
    """依頼 req の動画を destination（mp4）に作り、最初のコマを返す。ending は、最後のコマにする絵。

    AI の準備も、モデルの取得も要らない。日本語の指示は、そのまま渡す。"""
    from . import minimax_h3 as local
    from .disposal import own_work
    from .frames import Frame
    from .generate_ai import BLACK
    from .save_location import ready_work_folder, saving
    name = quality()
    if not name:
        raise ValueError("オンライン版の設定が済んでいません。")
    ready_work_folder(destination)
    with saving(working=tempfile.gettempdir()), own_work(tempfile.TemporaryDirectory(
            prefix="moviemaker-ai-", ignore_cleanup_errors=True)) as tmp:
        folder = Path(tmp)
        side = PICTURE_SIDE[QUALITIES[name][1]] / min(req.size)
        drawn = tuple(round(length * side / 2) * 2 for length in req.size)

        def picture(source, file):
            if not source:
                return b""
            local.write_picture(source, folder / file, drawn)
            return (folder / file).read_bytes()
        body = order(req.prompt, req.seconds, req.size, name, picture(req.reference, local.PICTURE), picture(ending, local.ENDING))
        make(kept_key.read(KEY), body, folder / local.OUTPUT, check, stage)
        check()
        stage("動画化", f"{req.seconds} 秒の映像を作っています。")
        given = body["duration"]
        # 終わりのコマが決まっているときは全部を使い、速さで長さを合わせる。ほかは、頼まれた長さで切る
        local.to_mp4(folder, destination, req.seconds, req.fps, req.crf, req.size, given * local.RATE if ending or given == req.seconds else 0)
        pictures = local._pictures(folder, req.size, min(req.seconds, given))
        if all(max(rgb) < 16 for _, _, rgb in pictures):
            raise RuntimeError(BLACK)
        if preview:
            preview(str(folder / "0000.png"))
        return Frame(*pictures[0])
