"""Pinned, opt-in video weights. Verification is not an inference capability check."""
from __future__ import annotations

from contextlib import suppress
from contextvars import ContextVar
from dataclasses import dataclass
import errno
import hashlib
import hmac
from http.client import HTTPException, IncompleteRead
import os
from pathlib import Path, PurePosixPath
import shutil
import stat
import time
from email.utils import parsedate_to_datetime
from datetime import datetime, timezone
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

from . import net_route
from .atomic_output import commit_new_file
from .model_paths import shared_hub_dir

REPOSITORY = "Comfy-Org/Wan-2.2"
REVISION = "5df3a4a3ed0628002308022198249dbbbd045d09"
CHUNK_SIZE = 1024 * 1024
MAX_RANGE_RETRIES = 2
# 配布元が混雑（HTTP 429/503）で断ったときに、待ってから取り直す回数と待ち時間（秒）
BUSY_CODES = (429, 503)
MAX_BUSY_RETRIES = 3
BUSY_WAIT_DEFAULT = 10
BUSY_WAIT_MAX = 60
_WAIT_SLICE = 0.5
_sleep = time.sleep
# いまの取得の、中止を確かめる関数。モデルごとの取得の窓口（_open）を通さずに、_open_url へ渡す
_cancel_now = ContextVar("cancel_now", default=None)
# 完成した取りかけの名前を変えられないとき（Windows で、別の画面やウイルス対策が同じファイルを開いている間）に、
# 待ってやり直す回数と待ち時間（秒）
PUBLISH_RETRIES = 5
PUBLISH_WAIT = 0.2


# 失敗の文の結び。取りかけが残らない失敗で「取りかけの分も残る」と言わないように、2 つを使い分ける
KEPT_BOTH = "照合済みのファイルも取りかけの分も残り、次は続きから取ります"
KEPT_VERIFIED = "照合済みのファイルは残ります"
_RETRY_LEAD = "インターネットへの接続を確かめて、もう一度「ダウンロード」を押してください。"
_SPACE_LEAD = ("空きを作るか、空きのあるドライブを保存先（環境変数 LLM_HOME、または AtelIer の設定のモデルの置き場）に選んでから、"
               "もう一度「ダウンロード」を押してください。")
RETRY_HINT = _RETRY_LEAD + KEPT_BOTH
SPACE_HINT = _SPACE_LEAD + KEPT_BOTH
RESTART_NOTE = "配布元が続きからの取得に応じないため、最初から取得します。"
REFETCH_NOTE = "取りかけが壊れていたため、このファイルを最初から取り直しています。"


def format_size(size: int) -> str:
    """利用者に見せる容量。1 GB 未満は MB で出す（0.1 GB のような丸めを避ける）。"""
    if size < 1e9:
        return f"{size / 1e6:,.0f} MB"
    return f"{size / 1e9:.1f} GB"


class ModelStoreError(RuntimeError):
    pass


class ModelDownloadCancelled(ModelStoreError):
    pass


class ModelInvalidError(ModelStoreError):
    """公式の物と合わないファイルが、保存先に残っている。paths は、その場所。"""

    def __init__(self, text, paths):
        super().__init__(text)
        self.paths = tuple(paths)


class ModelRangeError(ModelStoreError):
    """配布元が、頼んだ続きの範囲（Range）どおりに答えなかった。"""


@dataclass(frozen=True)
class ModelFile:
    path: str
    size: int
    sha256: str

    def __post_init__(self):
        parts = self.path.split("/")
        if (any(not p or p in {".", ".."} or "\\" in p or ":" in p for p in parts)
                or PurePosixPath(self.path).suffix != ".safetensors"
                or self.size < 1 or len(self.sha256) != 64
                or any(c not in "0123456789abcdef" for c in self.sha256)):
            raise ValueError("Invalid model manifest entry.")


# Primary source: Hugging Face tree API at the pinned commit above.
FILES = (
    ModelFile("split_files/diffusion_models/wan2.2_ti2v_5B_fp16.safetensors",
              9_999_658_848, "456f901338bd9eadbded3828b819109a9b68e8a525ca5cf8d0049a69fcfeca1e"),
    ModelFile("split_files/text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors",
              6_735_906_897, "c3355d30191f1f066b26d93fba017ae9809dce6c627dda5f6a66eaa651204f68"),
    ModelFile("split_files/vae/wan2.2_vae.safetensors",
              1_409_400_960, "e40321bd36b9709991dae2530eb4ac303dd168276980d3e9bc4b6e2b75fed156"),
)
TOTAL_BYTES = sum(item.size for item in FILES)


@dataclass(frozen=True)
class FileState:
    artifact: ModelFile
    path: Path
    status: str  # "missing" | "invalid" | "verified"


def snapshot_root(cache: str | Path | None = None) -> Path:
    """Separate the pinned files from HF's internal blobs/refs and other apps."""
    raw = cache if cache is not None else shared_hub_dir()
    if raw is None:
        raise ModelStoreError("共有モデルの保存先を指定してください。")
    return (Path(raw).expanduser().resolve()
            / "moviemaker-video" / "Comfy-Org--Wan-2.2" / REVISION)


def _location(root: Path, artifact: ModelFile) -> Path:
    path = root.joinpath(*PurePosixPath(artifact.path).parts)
    # Before touching anything, reject aliases within the managed tree.
    cur = path
    while cur != root.parents[2]:
        try:
            info = cur.lstat()
        except FileNotFoundError:
            pass
        else:
            if (stat.S_ISLNK(info.st_mode)
                    or (getattr(info, "st_file_attributes", 0) & 0x400)):
                raise ModelStoreError(f"リンク先のモデルは使用しません: {cur.name}")
        cur = cur.parent
    return path


def _cancelled(cancel):
    if cancel is not None and cancel():
        raise ModelDownloadCancelled("モデルの取得を中止しました。")


def _check(root: Path, artifact: ModelFile, cancel=None) -> FileState:
    path = _location(root, artifact)
    try:
        info = path.lstat()
    except FileNotFoundError:
        return FileState(artifact, path, "missing")
    if not stat.S_ISREG(info.st_mode) or info.st_size != artifact.size:
        return FileState(artifact, path, "invalid")
    sha = hashlib.sha256()
    with path.open("rb") as src:
        while True:
            _cancelled(cancel)
            chunk = src.read(CHUNK_SIZE)
            if not chunk:
                break
            sha.update(chunk)
        after = os.fstat(src.fileno())
    current = path.lstat()
    stable = (after.st_mtime_ns, after.st_size, after.st_dev, after.st_ino)
    actual = (current.st_mtime_ns, current.st_size, current.st_dev, current.st_ino)
    original = (info.st_mtime_ns, info.st_size, info.st_dev, info.st_ino)
    okay = stable == actual == original and hmac.compare_digest(sha.hexdigest(), artifact.sha256)
    return FileState(artifact, path, "verified" if okay else "invalid")


def files_present(root: Path, files) -> bool:
    """全ファイルがあり、容量が合っているか。中身（SHA-256）は読まないので速い。

    画面を開いたときの「取得済み／未取得」の表示用。正しさの照合は _check で行う。
    """
    try:
        for artifact in files:
            info = _location(root, artifact).lstat()
            if not stat.S_ISREG(info.st_mode) or info.st_size != artifact.size:
                return False
    except (OSError, ModelStoreError):
        return False
    return True


def _no_drive(root):
    return (f"モデルの保存先のドライブ（{root.anchor}）が見つかりません。"
            "外付けのドライブやネットワークのドライブなら、つないでから、")


def require_sizes(root: Path, files, name: str):
    """作成の前の、大きさだけの確かめ。無いか大きさの違うファイルがあれば、その名前と、次にすることを出して止める。"""
    wrong = []
    for artifact in files:
        try:
            info = _location(root, artifact).lstat()
        except FileNotFoundError:
            info = None
        if info is None or not stat.S_ISREG(info.st_mode) or info.st_size != artifact.size:
            wrong.append(artifact.path)
    if wrong:
        if not Path(root.anchor).exists():  # 外れているだけなので、壊れているとも、取得し直すようにとも言わない
            raise ModelStoreError(f"{_no_drive(root)}もう一度お試しください。")
        more = f"、ほか {len(wrong) - 3} 件" if len(wrong) > 3 else ""
        raise ModelStoreError(f"{name} のファイルが不足または破損しています: {'、'.join(wrong[:3])}{more}。"
                              "ヘルプメニューの「モデル一覧…」で取得し直してください。")


# 画面を開いたときに中身まで照合するファイルの大きさの上限。設定のファイルだけが入り、重みは入らない
SMALL_FILE = 1024 * 1024


def broken_files(root: Path, files) -> tuple[str, ...]:
    """公式の物と合わないファイルの、保存先から見た場所。大きさと、小さなファイルの中身を見る（重みは読まないので速い）。"""
    broken = []
    for artifact in files:
        try:
            path = _location(root, artifact)
            info = path.lstat()
            if (not stat.S_ISREG(info.st_mode) or info.st_size != artifact.size
                    or artifact.size <= SMALL_FILE and _check(root, artifact).status == "invalid"):
                broken.append(artifact.path)
        except (OSError, ModelStoreError):
            continue  # 無いファイルと、読めない置き場は、取得と照合の側で伝える
    return tuple(broken)


def verify_video_files(cache: str | Path | None = None, *, cancel=None) -> tuple[FileState, ...]:
    """Hash files entirely offline; never creates or removes any path."""
    root = snapshot_root(cache)
    return tuple(_check(root, item, cancel) for item in FILES)


def _allowed_https(url: str) -> bool:
    try:
        p = urlsplit(url)
        host, port = p.hostname or "", p.port
    except ValueError:
        return False
    return (p.scheme == "https" and port in (None, 443)
            and p.username is None and p.password is None
            and (host in {"huggingface.co", "cdn-lfs.huggingface.co",
                         "cdn-lfs-us-1.hf.co", "cdn-lfs.hf.co",
                         "cas-bridge.xethub.hf.co"}
                 or host.endswith(".cdn.hf.co")))


class _HubRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if not _allowed_https(newurl):
            raise ModelStoreError("公式配布先ではないリダイレクトを拒否しました。")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _open_url(url, headers):
    """url を開く。つながらないときだけ、つなぎ方を替えて開き直す。どれでもつながらなければ、初めの失敗を出す。"""
    ways = net_route.Ways(certificates=False)
    cancel = _cancel_now.get()
    first = None
    while True:
        try:
            # 中継サーバーを通すと Request の中身が書き換わるので、開くたびに作る
            stream = build_opener(_HubRedirect(), *ways.handlers()).open(Request(url, headers=headers), timeout=30)
        except HTTPError:
            ways.keep()  # 断られても、配布元まではつながっている
            raise
        except (URLError, TimeoutError, ConnectionError, HTTPException) as exc:
            first = first or exc
            again = ways.other(net_route.cause_of(exc), lambda: _cancelled(cancel))
            _cancelled(cancel)  # 答えを待つ間に押された中止を、通信の失敗にも、次の接続の待ち時間（最長 30 秒）にもしない
            if not again:
                raise first
            continue
        ways.keep()
        return stream


def _request_stream(artifact, *, start=0, repository=REPOSITORY, revision=REVISION):
    path = quote(artifact.path, safe="/")
    url = f"https://huggingface.co/{repository}/resolve/{revision}/{path}?download=true"
    headers = {"Accept-Encoding": "identity"}
    if start:
        headers["Range"] = f"bytes={start}-"
    stream = _open_url(url, headers)
    encoding = stream.headers.get("Content-Encoding", "identity").lower()
    length = stream.headers.get("Content-Length")
    expected = artifact.size - start
    complete = length is None or length == str(expected)
    ranged = stream.headers.get("Content-Range") == f"bytes {start}-{artifact.size - 1}/{artifact.size}"
    if (not _allowed_https(stream.geturl()) or encoding != "identity" or not complete
            or (start and (stream.status != 206 or not ranged))
            or (not start and stream.status != 200)):
        stream.close()
        raise (ModelRangeError if start else ModelStoreError)("配布元の応答とモデルの範囲が一致しません。")
    return stream


def _official_stream(artifact):
    return _request_stream(artifact)


def _official_resume(artifact, start):
    if not 0 < start < artifact.size:
        raise ValueError("Invalid resume offset")
    return _request_stream(artifact, start=start)


def _retry_after(headers) -> float:
    """Retry-After（秒数または日時）から待つ秒数を決める。無い・読めないときは既定値。"""
    raw = (headers.get("Retry-After") if headers is not None else None) or ""
    raw = raw.strip()
    wait = None
    if raw.isdigit():
        wait = int(raw)
    elif raw:
        try:
            when = parsedate_to_datetime(raw)
        except (TypeError, ValueError, IndexError):
            when = None
        if when is not None:
            if when.tzinfo is None:
                when = when.replace(tzinfo=timezone.utc)
            wait = (when - datetime.now(timezone.utc)).total_seconds()
    if wait is None:
        wait = BUSY_WAIT_DEFAULT
    return max(0.0, min(float(wait), BUSY_WAIT_MAX))


def _wait(seconds, cancel):
    """少しずつ眠り、そのたびに中止を確かめる（待っている間も「中止」が効くように）。"""
    left = seconds
    while left > 0:
        _cancelled(cancel)
        step = min(_WAIT_SLICE, left)
        _sleep(step)
        left -= step
    _cancelled(cancel)


def _open_busy_aware(open_stream, cancel):
    """配布元が混雑で断ったら（429/503）、Retry-After だけ待って最大 MAX_BUSY_RETRIES 回取り直す。"""
    busy = 0
    while True:
        current = _cancel_now.set(cancel)
        try:
            return open_stream()
        except HTTPError as exc:
            if exc.code not in BUSY_CODES or busy >= MAX_BUSY_RETRIES:
                raise
            wait = _retry_after(exc.headers)
            with suppress(Exception):
                exc.close()
            busy += 1
            _wait(wait, cancel)
        finally:
            _cancel_now.reset(current)


def _incoming(src):
    try:
        return src.read(CHUNK_SIZE), False
    except IncompleteRead as exc:
        return exc.partial, True
    except (TimeoutError, ConnectionError):
        return b"", True


def _partial_path(path: Path) -> Path:
    """取りかけの置き場。照合を通るまで最終の名前にせず、中止・失敗のあとも残して次に続きから使う。"""
    return path.with_name(path.name + ".part")


def _usable_partial(part: Path, artifact) -> int:
    """続きに使える取りかけの長さ。無い・大きすぎる・リンクなど、使えないときは 0。"""
    try:
        info = part.lstat()
    except FileNotFoundError:
        return 0
    if (not stat.S_ISREG(info.st_mode) or info.st_nlink != 1
            or (getattr(info, "st_file_attributes", 0) & 0x400)):
        return 0
    return info.st_size if info.st_size <= artifact.size else 0


def _shown(root, path):
    """保存先から見たファイルの場所。同じ名前のファイル（config.json）が、別のフォルダーにもあるため。"""
    try:
        return path.relative_to(root).as_posix()
    except ValueError:
        return path.name


def partial_files(root: Path, files) -> tuple[tuple[str, int], ...]:
    """続きに使える取りかけの (保存先から見た名前, 大きさ)。中身は読まないので速い。

    取りかけは完成品の一覧に出ないので、画面を開いたときと空き不足のときに、あることと場所を伝えるために使う。
    """
    found = []
    for artifact in files:
        try:
            part = _partial_path(_location(root, artifact))
            size = _usable_partial(part, artifact)
        except (OSError, ModelStoreError):
            continue
        if size:
            found.append((_shown(root, part), size))
    return tuple(found)


def partial_size_text(size: int) -> str:
    """取りかけの大きさ。1 MB 未満は、0 MB と出さずにバイトで出す。"""
    return f"約{format_size(size)}" if size >= 1_000_000 else f"{size:,} バイト"


def _partial_note(partials) -> str:
    """空き不足のときに添える、取りかけの場所と、空きを作る手段。取りかけが無ければ空。"""
    if not partials:
        return ""
    name, size = partials[0]
    more = f"、ほか {len(partials) - 1} 件" if len(partials) > 1 else ""
    return (f"取りかけは、保存先の {name}（{partial_size_text(size)}）{more}です。"
            "空きが要るときは、このファイルを別の場所へ移すか、消してください（消すと、次は最初から取得します）。")


def _busy_elsewhere(part: Path) -> ModelStoreError:
    return ModelStoreError(f"このファイルは別の画面で取得中です: {part.name.removesuffix('.part')}。"
                           "そちらが終わってから、もう一度「ダウンロード」を押してください")


def _lock_partial(fd) -> bool:
    """ほかの画面と同じ取りかけに混ぜて書かないための印。ファイルを閉じると外れる。"""
    try:
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as exc:
        # 印の仕組みが無い保存先（一部のネットワークドライブ）では、印なしで続ける。
        # 混ざっても、最後の SHA-256 の照合で落ちる
        return exc.errno not in (errno.EACCES, errno.EAGAIN, errno.EDEADLK)
    return True


def _open_partial(part: Path, artifact, shown=None):
    """取りかけを（無ければ作って）開き、自分だけが書けるようにする。"""
    if not _usable_partial(part, artifact):
        # リンクなら、つながった先のファイルに触れず、リンクだけを外す
        with suppress(FileNotFoundError):
            info = part.lstat()
            if stat.S_ISDIR(info.st_mode):
                # 利用者が置いた物かもしれないので、消さない。どのフォルダーかと、続け方（移す）を伝える
                raise ModelStoreError(f"取りかけを置く場所に、同じ名前のフォルダーがあります: {shown or part.name}。"
                                      "このフォルダーを保存先の外へ移してから、もう一度「ダウンロード」を押してください。")
            if info.st_size > artifact.size or not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                part.unlink()
    fd = os.open(part, os.O_RDWR | os.O_CREAT | getattr(os, "O_BINARY", 0)
                 | getattr(os, "O_NOFOLLOW", 0), 0o600)
    dst = os.fdopen(fd, "r+b")
    try:
        mine = _lock_partial(fd)
        if mine:
            # 印を取るまでの間に、ほかの画面が完成させて片付けていないか
            now, current = os.fstat(fd), part.lstat()
            mine = os.path.samestat(now, current) and now.st_nlink == 1
    except FileNotFoundError:
        mine = False
    except BaseException:
        dst.close()
        raise
    if not mine:
        dst.close()
        raise _busy_elsewhere(part)
    return dst


def _publish(tmp: Path, path: Path, cancel):
    """照合を通った取りかけを、最終の名前にする。

    Windows では、別の画面、ウイルス対策、検索の索引が同じ取りかけを開いている間、名前の変更が
    共有違反（PermissionError）で断られる。相手はすぐに閉じるので、短く待ってやり直す。
    それでも変えられないときは、誰が開いているかは分からないので、原因を 1 つに決めずに、
    取得した分が残ることと、次にすることを伝える（取りかけは完成したまま残り、次は通信なしで終わる）。
    """
    for attempt in range(PUBLISH_RETRIES + 1):
        try:
            return commit_new_file(tmp, path)
        except PermissionError:
            if attempt == PUBLISH_RETRIES:
                raise ModelStoreError(
                    "このファイルを、別の画面かほかのアプリ（ウイルス対策など）が使っているため、保存を終えられませんでした: "
                    f"{path.name}。取得した分は残っています。"
                    "少し待ってから、もう一度「ダウンロード」を押してください。") from None
            _wait(PUBLISH_WAIT, cancel)


ASIDE = ".broken"  # 壊れたファイルの名前の後ろに付ける印


def set_aside(path: Path, check=lambda: None) -> Path:
    """壊れたファイルを、消さずに、同じフォルダーの中で名前だけ変えて、取り直せるようにする。変えたあとの場所を返す。

    利用者が置いた物かもしれないので、前に残した物も上書きしない。
    """
    target, count = path.with_name(path.name + ASIDE), 1
    while os.path.lexists(target):
        count += 1
        target = path.with_name(f"{path.name}{ASIDE}-{count}")
    for attempt in range(PUBLISH_RETRIES + 1):
        try:
            os.rename(path, target)
            return target
        except PermissionError:  # Windows では、ウイルス対策などが開いている間は、名前を変えられない
            if attempt == PUBLISH_RETRIES:
                raise ModelStoreError(f"壊れたファイルを、ほかのアプリ（ウイルス対策など）が使っているため、取得し直せませんでした: {path}。"
                                      "少し待ってから、もう一度「ダウンロード」を押してください。") from None
            check()
            _sleep(PUBLISH_WAIT)


def aside_note(paths) -> str:
    """set_aside で残したファイルの場所と、消してよいことの説明。"""
    return f"壊れたファイルは、消さずに、名前の後ろに「{ASIDE}」を付けて残してあります。使わないので、消してかまいません: {paths[0]}" + (
        f"、ほか {len(paths) - 1} 件" if len(paths) > 1 else "")


def _open_from(artifact, start, opener, resume, cancel):
    """start からの続きを開く。(応答, 続きか) を返し、配布元が Range に応じなければ最初から開く。"""
    if start:
        try:
            return _open_busy_aware(lambda: resume(artifact, start), cancel), True
        except ModelRangeError:
            pass
        except HTTPError as exc:
            if exc.code != 416:
                raise
            # 断られた応答の後始末。通信の失敗と、中身の無い応答（閉じる物が無い）だけを見逃す。
            with suppress(OSError, HTTPException, AttributeError, KeyError):
                exc.close()
    return _open_busy_aware(lambda: opener(artifact), cancel), False


def _stage_one(root, state, opener, progress, cancel, resume=None):
    path = state.path
    artifact = state.artifact
    _cancelled(cancel)
    path.parent.mkdir(parents=True, exist_ok=True)
    _location(root, artifact)
    tmp = _partial_path(path)
    try:
        dst = _open_partial(tmp, artifact, _shown(root, tmp))
    except ModelStoreError:
        # 取りかけが残っていれば、別の画面がまだ使っている
        if os.path.lexists(tmp) or _check(root, artifact, cancel).status != "verified":
            raise
        return  # 開くまでの間に、別の画面が完成させた
    # 中身が誤りだと分かったとき、完成したとき、空のときだけ消す。それ以外は続きのために残す
    discard = False

    def kept():
        """失敗の文の結び。取りかけが残るときだけ、続きから取れると伝える。"""
        with suppress(OSError):
            if not discard and tmp.lstat().st_size:
                return KEPT_BOTH
        return KEPT_VERIFIED

    try:
        with dst:
            sha = hashlib.sha256()
            count = 0
            ranges = 0
            if resume is None:
                dst.truncate(0)
            while chunk := dst.read(CHUNK_SIZE):
                _cancelled(cancel)
                sha.update(chunk)
                count += len(chunk)
            if count and progress is not None:
                progress(artifact, count, artifact.size)
            # 前の回の取りかけを、照合に含めているか。含めた照合が落ちたら、壊れていたのは取りかけ
            carried = count > 0
            while True:
                while count != artifact.size:
                    _cancelled(cancel)
                    stream, continued = _open_from(artifact, count, opener, resume, cancel)
                    with stream as src:
                        if not continued:
                            if count:
                                # 進み具合の表示が戻るので、理由を 1 回伝える
                                note = getattr(progress, "note", None)
                                if note is not None:
                                    note(artifact, RESTART_NOTE)
                            carried = False
                            sha = hashlib.sha256()
                            count = 0
                        dst.seek(count)
                        dst.truncate()
                        while True:
                            _cancelled(cancel)
                            chunk, interrupted = _incoming(src)
                            if chunk:
                                count += len(chunk)
                                if count > artifact.size:
                                    discard = True
                                    raise ModelStoreError(f"モデルの容量が一致しません: {path.name}")
                                dst.write(chunk)
                                sha.update(chunk)
                                if progress is not None:
                                    progress(artifact, count, artifact.size)
                            if interrupted or not chunk:
                                break
                    if count == artifact.size:
                        break
                    if resume is None or not count or ranges >= MAX_RANGE_RETRIES:
                        raise ModelStoreError(f"モデルの取得が途中で止まりました: {path.name}。{_RETRY_LEAD}"
                                              f"{KEPT_BOTH if count else KEPT_VERIFIED}")
                    ranges += 1
                if hmac.compare_digest(sha.hexdigest(), artifact.sha256):
                    break
                if not carried:
                    discard = True
                    raise ModelStoreError(f"モデルの容量または SHA-256 が一致しません: {path.name}")
                # 壊れていたのは取りかけなので、押し直しを求めず、このファイルだけを最初から取り直す。
                # carried を下ろすので、取り直した物の照合が落ちたら、繰り返さずに失敗で返る
                carried = False
                sha = hashlib.sha256()
                count = ranges = 0
                dst.seek(0)
                dst.truncate()
                note = getattr(progress, "note", None)
                if note is not None:
                    note(artifact, REFETCH_NOTE)
                if progress is not None:
                    progress(artifact, 0, artifact.size)
            dst.flush()
            os.fsync(dst.fileno())
        _cancelled(cancel)
        _location(root, artifact)
        # Atomic no-replace publication. If a file appeared, never replace it.
        try:
            _publish(tmp, path, cancel)
        except FileNotFoundError:
            # 照合のために閉じてから名前を変えるまでの間に、別の画面が同じ取りかけを完成させると、取りかけは無くなる
            if _check(root, artifact, cancel).status != "verified":
                raise
        except FileExistsError:
            discard = True
            if _check(root, artifact, cancel).status != "verified":
                raise ModelStoreError(f"既存ファイルがあるため上書きしません: {path.name}") from None
        discard = True
    except HTTPError as exc:
        if exc.code in (429, 503):
            # 接続はできているが、配布元が回数制限や混雑で断っている。接続を疑わせず、待つよう伝える
            raise ModelStoreError(f"配布元が混み合っているため、取得を断られました（HTTP {exc.code}）: {path.name}。"
                                  f"数分待ってから、もう一度「ダウンロード」を押してください。{kept()}") from None
        raise ModelStoreError(f"配布元からファイルを受け取れませんでした（HTTP {exc.code}）: {path.name}。"
                              f"時間をおいて、もう一度「ダウンロード」を押してください。{kept()}") from None
    except (URLError, TimeoutError, ConnectionError, HTTPException):
        # 接続後の応答待ちで切れたときは URLError に包まれずに届くので、まとめて通信の失敗として扱う
        raise ModelStoreError(f"通信に失敗しました: {path.name}。{_RETRY_LEAD}{kept()}") from None
    except OSError as exc:
        if exc.errno != errno.ENOSPC:
            raise
        # 取りかけが保存先を使ったまま残るので、どこにあるかと、空きを作る手段を伝える
        note = _partial_note(partial_files(root, (artifact,))) if kept() == KEPT_BOTH else ""
        raise ModelStoreError(f"保存先の空き容量が足りなくなりました。{_SPACE_LEAD}{kept()}。{note}") from None
    finally:
        with suppress(FileNotFoundError):
            if discard or tmp.lstat().st_size == 0:
                tmp.unlink()


def _windows_volume_format(path):
    """Detect the actual existing volume, including mounted directories."""
    if os.name != "nt":
        return None
    import ctypes as c
    from ctypes import wintypes as w
    kernel = c.WinDLL("kernel32", use_last_error=True)
    volume_path = kernel.GetVolumePathNameW
    volume_path.argtypes = (w.LPCWSTR, w.LPWSTR, w.DWORD)
    volume_path.restype = w.BOOL
    volume_information = kernel.GetVolumeInformationW
    volume_information.argtypes = (w.LPCWSTR, w.LPWSTR, w.DWORD,
                                    c.POINTER(w.DWORD), c.POINTER(w.DWORD),
                                    c.POINTER(w.DWORD), w.LPWSTR, w.DWORD)
    volume_information.restype = w.BOOL
    root = c.create_unicode_buffer(32768)
    fmt = c.create_unicode_buffer(261)
    if volume_path(str(path), root, len(root)) and volume_information(
            root.value, None, 0, None, None, None, fmt, len(fmt)):
        return fmt.value.upper()
    # Some remote filesystems do not reveal their type. Only reject a known FAT.
    return None



def _install(root, files, opener, progress=None, cancel=None, *, resume=None):
    states = tuple(_check(root, item, cancel) for item in files)
    invalid = [_shown(root, s.path) for s in states if s.status == "invalid"]
    if invalid:
        # 利用者が置いたファイルかもしれないので、消さない。どのファイルかと、続け方（移す）を伝える。
        # 1 件ずつ伝えると、移すたびに次の 1 件で止まるので、全部を出す
        raise ModelInvalidError(f"容量または SHA-256 が異なる既存ファイルは上書きしません: {'、'.join(invalid)}。"
                                "このファイルを保存先のフォルダーの外へ移してから、もう一度「ダウンロード」を押してください。",
                                [s.path for s in states if s.status == "invalid"])
    needed = sum(s.artifact.size for s in states if s.status == "missing")
    missing = needed > 0
    if missing:
        anchor = root
        while not anchor.exists():
            if anchor == anchor.parent:  # ドライブそのものが無い。上へたどっても終わらない
                raise ModelStoreError(f"{_no_drive(root)}もう一度「ダウンロード」を押してください。")
            anchor = anchor.parent
        if (any(s.status == "missing" and s.artifact.size >= 2**32 for s in states)
                and _windows_volume_format(anchor) in {"FAT", "FAT12", "FAT16", "FAT32"}):
            raise ModelStoreError(
                "FAT32などの保存先は4 GB以上のファイルを保存できません。"
                "モデルの保存先（LLM_HOME）にNTFSまたはexFATを指定してください。")
        # 取りかけの分はもう保存先を使っているので、これから要る分だけを比べる
        partials = partial_files(root, [s.artifact for s in states if s.status == "missing"])
        needed -= sum(size for _, size in partials)
        free = shutil.disk_usage(anchor).free
        if free < needed:
            raise ModelStoreError(f"保存先の空き容量が足りません（必要: 約{format_size(needed)}・{needed:,} バイト、空き: 約{format_size(free)}・{free:,} バイト）。"
                                  + (f"{SPACE_HINT}。{_partial_note(partials)}" if partials else f"{_SPACE_LEAD}{KEPT_VERIFIED}"))
    if not missing:
        # Everything was already checked above; nothing was written, so a
        # second full read would only double the time on large models.
        return states
    for item in states:
        if item.status == "missing":
            _stage_one(root, item, opener, progress, cancel, resume)
    verified = tuple(_check(root, item, cancel) for item in files)
    if any(item.status != "verified" for item in verified):
        raise ModelStoreError("取得後にファイルが変わったため、確認できません。")
    return verified


def download_video_files(*, confirmed_revision: str, cache: str | Path | None = None,
                         progress=None, cancel=None) -> tuple[FileState, ...]:
    """Explicitly download only this manifest; nothing is fetched at import
    time. If a transfer is interrupted, the missing part is resumed with
    Range requests, up to MAX_RANGE_RETRIES automatic retries. After a failure
    or a cancel the ".part" file stays, and the next call continues from it; it
    is published only after its full SHA-256 matches. When the hub
    answers 429/503, it waits (Retry-After) and retries up to MAX_BUSY_RETRIES."""
    if confirmed_revision != REVISION:
        raise ModelStoreError("公式モデルのこの版の取得を明示的に確認してください。")
    return _install(snapshot_root(cache), FILES, _official_stream, progress, cancel, resume=_official_resume)
