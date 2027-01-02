"""Pinned, opt-in video weights. Verification is not an inference capability check."""
from __future__ import annotations

from contextlib import contextmanager, suppress
from contextvars import ContextVar
from dataclasses import dataclass, replace
import errno
import hashlib
import hmac
from http.client import HTTPException, HTTPResponse, IncompleteRead
import os
from pathlib import Path, PurePosixPath
import shutil
import ssl
import stat
import time
import uuid
from email.utils import parsedate_to_datetime
from datetime import datetime, timezone
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

from . import lanes, net_route
from .atomic_output import commit_new_file
from .model_paths import hub_folder, shared_hub_dir, spare_hubs

REPOSITORY = "Comfy-Org/Wan-2.2"
REVISION = "5df3a4a3ed0628002308022198249dbbbd045d09"
CHUNK_SIZE = 1024 * 1024
# 取得が切れたとき、つなぎ直す前の待ち時間（秒）。少しでも進めば最初に戻る。全部を待っても 1 バイトも進まなければ打ち切る。
# 最初は待たない。Wi-Fi の切り替わりや回線の再起動は数十秒で戻るので、合わせて約 2 分待つ
STALL_WAITS = (0, 2, 5, 10, 20, 30, 60)
MAX_RANGE_RETRIES = len(STALL_WAITS)
# 配布元が混雑（HTTP 429/503）で断ったときに、待ってから取り直す回数と待ち時間（秒）
BUSY_CODES = (429, 503)
MAX_BUSY_RETRIES = 3
BUSY_WAIT_DEFAULT = 10
# Hugging Face の回数制限は 5 分の枠で数え、断るときに、枠が空くまでの秒数を Retry-After で返す。枠の長さまでは、言われたとおりに待つ
BUSY_WAIT_MAX = 300
_WAIT_SLICE = 0.5
_sleep = time.sleep
# いまの取得の、中止を確かめる関数。モデルごとの取得の窓口（_open）を通さずに、_open_url へ渡す
_cancel_now = ContextVar("cancel_now", default=None)
# いまの照合の進みを知らせる関数（ファイル、読んだ量、大きさ）。照合だけを頼む窓口（verified_root など）の形を変えずに、_check へ渡す
_read_now = ContextVar("read_now", default=None)
# 配布元に案内された、中身のある場所（URL ごと）。案内の窓口は、頼める回数が決まっているので、分けた取得（_straight）では、ここから続けて取る
_places = ContextVar("places", default=None)
_straight_now = ContextVar("straight_now", default=False)
WINDOWS = os.name == "nt"
# 完成した取りかけの名前を変えられないとき（Windows で、別の画面やウイルス対策が同じファイルを開いている間）に、
# 待ってやり直す回数と待ち時間（秒）。数 GB のファイルの検査には数十秒かかるので、合わせて 2 分待つ
PUBLISH_RETRIES = 240
PUBLISH_WAIT = 0.5
HOLD_TOLD = 2  # この回数を待っても使えなければ、待っていることを知らせる（約 1 秒）


# 失敗の文の結び。取りかけが残らない失敗で「取りかけの分も残る」と言わないように、2 つを使い分ける
KEPT_BOTH = "照合済みのファイルも取りかけの分も残り、次は続きから取ります"
KEPT_VERIFIED = "照合済みのファイルは残ります"
_RETRY_LEAD = "インターネットへの接続を確かめて、もう一度「ダウンロード」を押してください。"
_SPACE_LEAD = ("空きを作るか、空きのあるドライブを保存先（環境変数 LLM_HOME、または AtelIer の設定のモデルの置き場）に選んでから、"
               "もう一度「ダウンロード」を押してください。")
RETRY_HINT = _RETRY_LEAD + KEPT_BOTH
SPACE_HINT = _SPACE_LEAD + KEPT_BOTH
HOSTS = "huggingface.co と、hf.co で終わる宛先（どちらも https、443 番）"
LOCAL = "取得した物を使う…"
# 回線の側が止めているときの、次にすること。待っても押し直しても変わらないので、道を変える
OTHER_WAY = (f"モデルは {HOSTS} から取得します。別の回線（スマートフォンのテザリングなど）で試すか、回線の管理者に、この宛先を通すよう頼んでください。"
             f"別の PC で取得した物があれば、「{LOCAL}」で、そのフォルダーを選んでください。")
RESTART_NOTE = "配布元が続きからの取得に応じないため、最初から取得します。"
HOLD_NOTE = "ほかのアプリ（ウイルス対策など）がこのファイルを使っているため、終わるのを待っています（最長 2 分）。"
CUT_NOTE = "通信が切れたため、つなぎ直しています。取得した分は残っています。"
# 配布元が混雑で断ったときに、待っている間に出す。黙って待つと、止まったように見える
BUSY_NOTE = "配布元が混み合っているため、{}待ってから、自動で続けます。"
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


class _UnfitDrive(ModelStoreError):
    """保存先のドライブの形式では、大きいモデルを置けない。"""


class ModelBlockedError(ModelStoreError):
    """配布元の代わりに、回線の側（検査や制限の仕組み）が答えた。"""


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
    return settled(Path(raw).expanduser().resolve()
                   / "moviemaker-video" / "Comfy-Org--Wan-2.2" / REVISION, FILES)


def _spares(root):
    """root に書けないとき、同じモデルを代わりに置く場所。共有の置き場の外（場所を名指しされた物）には無い。"""
    try:
        if root.parents[2] != hub_folder().expanduser().resolve():
            return ()
        name = Path(*root.parts[-3:])
        return tuple(spare for hub in spare_hubs() if (spare := hub.expanduser().resolve() / name) != root)
    except (OSError, RuntimeError):
        return ()


def _moved_from(spare):
    """代わりの場所の隣に置く、もとの保存先の控え。利用者が保存先を選び直したら、そちらを使うために残す。"""
    return spare.with_name(spare.name + ".from")


def _origin(spare):
    """代わりの場所に物があるときの、もとの保存先。控えが無いか、読めないときは None。"""
    try:
        return Path(_moved_from(spare).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _left(root, files):
    """root でこれから取得する量。大きさの合うファイルと、続きに使える取りかけの分を引く。中身は読まない。"""
    missing = [item for item in files if not files_present(root, (item,))]
    return sum(item.size for item in missing) - sum(size for _, size in partial_files(root, missing))


def settled(root, files):
    """root にあるはずのモデルを、実際に読む場所。書けずに代わりの場所へ取得した物は、そちらを返す。

    取得の画面と、作成の処理の、どちらもここを通す。別々に決めると、取得済みなのに見つからない。
    途中まで取得した物は、控えのある間だけ、続きを取るためにそちらを返す。何も取れていない場所は返さない。
    控えだけが残っていても、もとの保存先を直せば使えるようにするため。
    読むだけで、書いて試すことはしない（何も作らない）。もとの保存先に戻すかは、取得を始めるとき（_install）に決める。
    """
    try:
        # 代わりの場所が無い PC がほとんどなので、共有の置き場の設定を読む前に、あるかを見る
        if not any(os.path.isdir(hub / root.parts[-3]) for hub in spare_hubs()):
            return root
        found = [spare for spare in _spares(root) if spare.is_dir()]
    except (OSError, RuntimeError):
        return root
    if not found:
        return root
    here = files_present(root, files)
    best, least = root, sum(item.size for item in files)
    for spare in found:
        moved = _origin(spare) == root
        if files_present(spare, files):
            if moved or not here:
                return spare
        elif moved and not here and (left := _left(spare, files)) < least:
            best, least = spare, left
    return best


def _is_alias(info) -> bool:
    """別の場所を指すリンク（シンボリックリンク、ジャンクション）か。

    Windows の再解析ポイントの印は、クラウドと同期するフォルダー（OneDrive など）や、重複除去の働くドライブの、
    ふつうのファイルにも付く。印だけで断ると、取得し終えたモデルを無いと見て、毎回、取得を求める。種類まで見る。
    Python の lstat は、リンクでない種類のとき、種類を 0 で返す。
    """
    return stat.S_ISLNK(info.st_mode) or bool(getattr(info, "st_reparse_tag", 0) & 0x20000000)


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
            if _is_alias(info):
                raise ModelStoreError(f"リンク先のモデルは使用しません: {cur.name}")
        cur = cur.parent
    return path


def _cancelled(cancel):
    if cancel is not None and cancel():
        raise ModelDownloadCancelled("モデルの取得を中止しました。")


@contextmanager
def telling_check(tell):
    """この中で行う照合の進みを、tell(ファイル, 読んだ量, 大きさ) に知らせる。"""
    mark = _read_now.set(tell)
    try:
        yield
    finally:
        _read_now.reset(mark)


def _hash_open(src, artifact, cancel) -> str:
    """開いているファイルを初めから読み、SHA-256 を返す。"""
    sha, count, tell = hashlib.sha256(), 0, _read_now.get()
    src.seek(0)
    while chunk := src.read(CHUNK_SIZE):
        _cancelled(cancel)
        sha.update(chunk)
        count += len(chunk)
        if tell is not None:
            tell(artifact, count, artifact.size)
    return sha.hexdigest()


def _check(root: Path, artifact: ModelFile, cancel=None) -> FileState:
    """中身を読んで、公式の物と同じかを確かめる。

    読んでいる間に変わったかは、同じ聞き方で得た値どうしを比べる。開いたファイルの値（fstat）と、パスで聞いた値（lstat）は、
    exFAT やネットワークのドライブでは、同じファイルでも、時刻の丸めや番号が違うことがある。比べると、正しい物を壊れていると見る。
    変わっていたら、もう一度だけ読む。書き終えた時刻だけが遅れて付くドライブでも、2 回目には落ち着く。
    """
    path = _location(root, artifact)
    try:
        info = path.lstat()
    except FileNotFoundError:
        return FileState(artifact, path, "missing")
    if not stat.S_ISREG(info.st_mode) or info.st_size != artifact.size:
        return FileState(artifact, path, "invalid")

    def face(info):
        return info.st_mtime_ns, info.st_size, info.st_dev, info.st_ino
    for _ in range(2):
        with path.open("rb") as src:
            before = face(os.fstat(src.fileno()))
            if not hmac.compare_digest(_hash_open(src, artifact, cancel), artifact.sha256):
                return FileState(artifact, path, "invalid")
            steady = before == face(os.fstat(src.fileno()))
        now = path.lstat()
        if steady and face(now) == face(info):
            return FileState(artifact, path, "verified")
        info = now
    return FileState(artifact, path, "invalid")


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


def _refuse_elsewhere(url):
    if not _allowed_https(url):
        raise ModelBlockedError("公式配布先ではないリダイレクトを拒否しました。")


class _HubRedirect(net_route.HTTPSHandler, HTTPRedirectHandler):
    def __init__(self, refuse=None):
        super().__init__()
        self._refuse = refuse or _refuse_elsewhere

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        self._refuse(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _open_url(url, headers, refuse=None):
    """url を開く。つながらないときだけ、つなぎ方を替えて開き直す。どれでもつながらなければ、初めの失敗を出す。

    refuse は、行ってはいけない転送先のときに例外を出す関数。省くと、モデルの配布元（Hugging Face）だけを通す。"""
    refuse = refuse or _refuse_elsewhere
    ways = net_route.Ways(certificates=False)
    cancel = _cancel_now.get()
    first = curl = None
    if known := net_route.curl_known():
        try:
            return net_route.open_with_curl(url, headers, known, refuse)
        except HTTPError:
            raise
        except OSError:
            net_route.forget_curl()
    while True:
        try:
            # 中継サーバーを通すと Request の中身が書き換わるので、開くたびに作る
            stream = build_opener(_HubRedirect(refuse), *ways.handlers()).open(Request(url, headers=headers), timeout=30)
        except HTTPError:
            ways.keep()  # 断られても、配布元まではつながっている
            raise
        except (URLError, TimeoutError, ConnectionError, HTTPException) as exc:
            if net_route.leave_ipv6(exc):
                _cancelled(cancel)
                continue
            if first is None or net_route.refusal(exc) and not net_route.refusal(first):
                first = exc  # 回線が切れているのではないと分かる失敗を、先に伝える
            curl = net_route.curl_for(exc, ways.proxy()) or curl
            again = ways.other(net_route.cause_of(exc), lambda: _cancelled(cancel))
            _cancelled(cancel)  # 答えを待つ間に押された中止を、通信の失敗にも、次の接続の待ち時間（最長 30 秒）にもしない
            if not again:
                if curl:
                    try:
                        return net_route.open_with_curl(url, headers, curl, refuse)
                    except HTTPError:
                        raise
                    except OSError:
                        pass  # Windows の仕組みでもつながらない。初めの失敗を伝える
                net_route.forget_ipv6()
                raise first
            continue
        ways.keep()
        return stream


_local = ContextVar("local", default=None)  # いまの取得で、通信の代わりに使うフォルダー（LocalFiles）


class LocalFiles:
    """利用者が選んだフォルダーにある、別の PC で取得したファイル。通信の代わりに、ここから写す。

    ブラウザーで取ると、フォルダーが無くなり、同じ名前には (1) が付く。名前と置き方は見ずに、大きさと中身で見分ける。
    写したあとの照合は、取得のときと同じに行う。選んだフォルダーの中は変えない。
    """

    def __init__(self, folder, files, cancel=None, tell=None):
        sizes = {item.size for item in files}
        self._found, hashes = {}, {}
        for path in self._each(folder, cancel):
            with suppress(OSError):
                size = path.stat().st_size
                if size in sizes and path.is_file():
                    self._found.setdefault(size, []).append(path)
        self._paths = {}
        for item in files:
            for path in self._found.get(item.size, ()):
                with suppress(OSError):
                    if path not in hashes:
                        if tell:
                            tell(path)
                        hashes[path] = self._sum(path, cancel)
                    if hashes[path] == item.sha256:
                        self._paths[item.sha256] = path
                        break

    def paths(self):
        return dict(self._paths)

    @staticmethod
    def _sum(path, cancel):
        sha = hashlib.sha256()
        with path.open("rb") as src:
            while chunk := src.read(CHUNK_SIZE):
                _cancelled(cancel)
                sha.update(chunk)
        return sha.hexdigest()

    def _each(self, folder, cancel):
        for place, _, names in os.walk(folder):
            _cancelled(cancel)
            yield from (Path(place, name) for name in names)

    def has(self, item):
        return item.sha256 in self._paths

    def open(self, item, start):
        if not self.has(item):
            raise ModelStoreError(absent_note((item,)))
        src = self._paths[item.sha256].open("rb")
        src.seek(start)
        return src


class OwnFiles(LocalFiles):
    """この PC の、ほかのアプリの置き場で見つけたファイル。足りない分は通信で取得する。folder は、ファイルの場所の並び。

    照合したあとも、ほかのアプリが中身を変えることがある。数十 GB を読み直さずに気づけるように、照合したときの印を覚えておく。
    """

    def __init__(self, *args, **kwargs):
        self._seen = {}
        super().__init__(*args, **kwargs)

    def _each(self, folder, cancel):
        yield from folder

    def _sum(self, path, cancel):
        self._seen[path] = self._identity(path)  # 読む前に覚える。読んでいる間の変更にも気づける
        return super()._sum(path, cancel)

    @staticmethod
    def _identity(path):
        found = path.resolve().stat()
        return found.st_dev, found.st_ino, found.st_size, found.st_mtime_ns

    def unchanged(self, item, place=None):
        """item が、照合したときのままか。place は、item につないだ場所（省くと、元のファイルを見る）。"""
        path = self._paths[item.sha256]
        try:
            return self._identity(place or path) == self._seen[path]
        except OSError:
            return False

    def open(self, item, start):
        src = super().open(item, start)
        if not self.unchanged(item):
            src.close()
            raise OSError(f"照合のあとに、ファイルが変わりました: {self._paths[item.sha256]}")
        return src


_own = ContextVar("own", default=None)  # いまの取得で、通信より先に使うファイル（OwnFiles）


@contextmanager
def using_own(own):
    """この間の取得は、own にある物を先に使い、無い物だけを通信で取得する。"""
    current = _own.set(own)
    try:
        yield
    finally:
        _own.reset(current)


_link = os.link


def _borrow(states):
    """own にある物を、写さずにつなげる。同じドライブなら、場所も時間も使わない。つなげない物は、取得のときに写す。

    中身は OwnFiles が照合してあるので、照合済みとして返す。照合のあとに変わった物は、つながずに取得へ回す。"""
    own, out = _own.get(), []
    for state in states:
        if own is not None and state.status == "missing" and own.has(state.artifact) and own.unchanged(state.artifact):
            with suppress(OSError):
                state.path.parent.mkdir(parents=True, exist_ok=True)
                _link(own.paths()[state.artifact.sha256].resolve(), state.path)
                if own.unchanged(state.artifact, state.path):
                    state = replace(state, status="verified")
                    _partial_path(state.path).unlink(missing_ok=True)  # 途中まで取得してあった分は、もう要らない
                else:
                    # つなぐ直前に変わった。外すのは、いま作ったつなぎだけで、元のファイルは残る。外せなければ、誤りのファイルとして伝える
                    state = replace(state, status="invalid")
                    state.path.unlink()
                    state = replace(state, status="missing")
        out.append(state)
    return tuple(out)


def lacking(root, files, local) -> tuple:
    """保存先にも、選んだフォルダーにも無いファイル。"""
    return tuple(item for item in files if not files_present(root, (item,)) and not local.has(item))


def absent_note(items) -> str:
    """選んだフォルダーに足りないファイルの知らせ。"""
    more = f"、ほか {len(items) - 5} 件" if len(items) > 5 else ""
    return (f"選んだフォルダーに、次のファイルがありません（別の版の物は使えません）: {'、'.join(item.path for item in items[:5])}{more}。"
            "別の PC の MovieMaker で同じモデルを取得し、そのモデルの保存先のフォルダーを丸ごと写して、選び直してください。")


@contextmanager
def using_local(local):
    """この間の取得は、通信をせずに、local から写す。"""
    current = _local.set(local)
    try:
        yield
    finally:
        _local.reset(current)


def _open_place(places, url, headers, *refuse):
    """前に案内された場所を開く。無いか、もう使えなければ None。混雑の返事は、窓口から頼み直さずに、そのまま伝える。"""
    if place := places.get(url):
        try:
            return _open_url(place, headers, *refuse)
        except HTTPError as exc:
            if exc.code in BUSY_CODES:
                raise
        except (OSError, HTTPException):
            pass
        places.pop(url, None)
    return None


def _straight(resume, artifact, start):
    """分けた取得の 1 本を開く。案内の窓口を通さずに、前に案内された場所から取る。"""
    mark = _straight_now.set(True)
    try:
        return resume(artifact, start)
    finally:
        _straight_now.reset(mark)


def _request_stream(artifact, *, start=0, repository=REPOSITORY, revision=REVISION, address="", allowed=None):
    """artifact の、start からの続きを開く。Hugging Face のほかから取る物は、address（場所）と allowed（行ってよい宛先か）を渡す。"""
    if local := _local.get():
        return local.open(artifact, start)
    if (own := _own.get()) and own.has(artifact):
        with suppress(OSError):  # 照合のあとに消えたか、変わったか、読めなくなった物は、配布元から取得する
            return own.open(artifact, start)
    path = quote(artifact.path, safe="/")
    url = address or f"https://huggingface.co/{repository}/resolve/{revision}/{path}?download=true"
    headers = {"Accept-Encoding": "identity"}
    if start:
        headers["Range"] = f"bytes={start}-"
    if allowed:
        def elsewhere(place):
            if not allowed(place):
                raise ModelBlockedError("公式配布先ではないリダイレクトを拒否しました。")
        refuse = (elsewhere,)
    else:
        allowed, refuse = _allowed_https, ()
    places = _places.get()
    stream = _open_place(places, url, headers, *refuse) if _straight_now.get() and places else None
    if stream is None:
        stream = _open_url(url, headers, *refuse)
        if places is not None and stream.geturl() != url:
            places[url] = stream.geturl()
    encoding = stream.headers.get("Content-Encoding", "identity").lower()
    length = stream.headers.get("Content-Length")
    expected = artifact.size - start
    complete = length is None or length == str(expected)
    ranged = stream.headers.get("Content-Range") == f"bytes {start}-{artifact.size - 1}/{artifact.size}"
    page = length is None and stream.headers.get("Content-Type", "").strip().lower().startswith("text/html")
    if not start and stream.status == 200 and (page or not complete or not allowed(stream.geturl())):
        stream.close()
        raise ModelBlockedError("配布元の応答とモデルの範囲が一致しません。")
    if (not allowed(stream.geturl()) or encoding != "identity" or not complete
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


# 待っても使えなかったファイルの文の終わり。権限が付いたままのファイルは、待っても直らないので、抜ける道も書く
_HELD_FIX = ("何度試しても同じときは、このファイルを別の場所へ移すか、別の保存先（環境変数 LLM_HOME、または AtelIer の設定の"
             "モデルの置き場）を選んでください。")
_IN_USE = (32, 33)  # Windows が、ほかのアプリがファイルを使っているときに返す番号


def _held(action, cancel, tell, folder, busy):
    """action を行う。ほかのアプリがファイルを開いていて断られたら、少しずつ待ってやり直す。

    Windows では、ウイルス対策や検索の索引が、できたばかりの大きいファイルを読み終えるまで、開くことも
    名前を変えることも、PermissionError で断られる。待っている間も中止できる。最後まで断られたら、busy の文で伝える。
    folder は、そのファイルのフォルダー。書けない場所は待っても直らないので、待たずに PermissionError を出す。
    ただし、使用中だと Windows がはっきり答えたときは、読むだけの場所でも待つ。
    """
    for attempt in range(PUBLISH_RETRIES + 1):
        try:
            return action()
        except PermissionError as exc:
            if not attempt and getattr(exc, "winerror", None) not in _IN_USE and _write_error(folder):
                raise
            if attempt == PUBLISH_RETRIES:
                raise ModelStoreError(busy) from None
        if attempt == HOLD_TOLD:
            tell()
        _wait(PUBLISH_WAIT, cancel)


def _tell(progress, artifact, text, done):
    """取得の途中で伝える文。画面は進み具合と一緒に出すので、いまの進み具合も渡す。空の文は、前の文を消す。"""
    note = getattr(progress, "note", None)
    if note is not None:
        note(artifact, text)
        progress(artifact, done, artifact.size)


def busy_note(wait):
    """配布元が混雑で断って待っている間に出す文。wait は、待つ秒数。2 分からは、近い分で言う。"""
    return BUSY_NOTE.format(f"約 {round(wait)} 秒" if wait < 120 else f"約 {int(wait / 60 + 0.5)} 分")


def _open_busy_aware(open_stream, cancel, tell=None):
    """配布元が混雑で断ったら（429/503）、Retry-After だけ待って最大 MAX_BUSY_RETRIES 回取り直す。

    tell には、待つ前に、待つ秒数を渡す（画面に、待っている理由を出すため）。"""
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
            if tell is not None and wait >= 1:
                tell(wait)
            _wait(wait, cancel)
        finally:
            _cancel_now.reset(current)


_CUTS = (URLError, TimeoutError, ConnectionError, HTTPException, ssl.SSLError)
# 上の種類に入らずに届く、回線が無くなった失敗
_LINE_LOST = (errno.ENETDOWN, errno.ENETUNREACH, errno.ENETRESET, errno.EHOSTUNREACH)


def _is_cut(exc):
    """つなぎ直せば続けられる失敗か。配布元がはっきり断った物（無いファイル、混雑）は数えない。"""
    if isinstance(exc, HTTPError):
        return exc.code >= 500 and exc.code not in BUSY_CODES
    return isinstance(exc, _CUTS) or isinstance(exc, OSError) and exc.errno in _LINE_LOST


GATHER_SECONDS = 1  # 遅い回線で、CHUNK_SIZE がたまるのを待つ秒数


def _gather(src, most):
    """届いた分を、most バイトか GATHER_SECONDS まで集めて返す。

    read(CHUNK_SIZE) は、1 MB そろうまで返らず、途中で切れると、届いていた分を捨てる。遅くて切れやすい回線では、
    つなぎ直すたびに同じ所から始まり、進み具合も動かない。
    """
    parts, size, end = [], 0, time.monotonic() + GATHER_SECONDS
    try:
        while size < most and (part := src.read1(most - size)):
            parts.append(part)
            size += len(part)
            if time.monotonic() >= end:
                break
    except (OSError, HTTPException) as exc:
        if not _is_cut(exc):
            raise
        return b"".join(parts), True
    return b"".join(parts), False


def _incoming(src, left=None):
    """src に届いた分（CHUNK_SIZE か left の、小さい方まで）と、切れたか。"""
    most = CHUNK_SIZE if left is None else min(left, CHUNK_SIZE)
    if isinstance(src, (HTTPResponse, net_route.CurlStream)):
        return _gather(src, most)
    try:
        return src.read(most), False
    except IncompleteRead as exc:
        return exc.partial, True
    except (OSError, HTTPException) as exc:
        if not _is_cut(exc):
            raise
        return b"", True


PAGE_LIMIT = 64 * 1024  # 制限の画面の大きさの目安。長さを伝えない応答は、ここまで届くか終わるまで、モデルかどうかを決めない
PAGE_SECONDS = 60  # 上の大きさに届かないまま待つ秒数
_PAGE_STARTS = (b"<!doctype html", b"<html", b"<head", b"<script", b"<meta")


def _first(src, artifact, count, cancel=None):
    """始めからの応答の、最初の分。取りかけを消す前に、モデルではない物を見分ける。(中身, 切れたか) を返す。

    回線が返す制限の画面は、長さ（Content-Length）を伝えないことがある。長さを伝える応答は、開いた所で比べてある。
    count は取りかけの大きさ。長さが分からないまま終わった短い応答は、画面なのか、切れたのかを決められないので、
    取りかけがあれば、空として返して残す。短い画面が少しずつ届くこともあるので、PAGE_LIMIT まで届くか終わるまで見る。
    """
    chunk, interrupted = _incoming(src)
    headers = getattr(src, "headers", None)
    if headers is None or headers.get("Content-Length") is not None:
        return chunk, interrupted
    ended, more, end = not chunk or interrupted, None, time.monotonic() + PAGE_SECONDS
    while not ended and len(chunk) < artifact.size and (more is None or len(chunk) < PAGE_LIMIT):
        if more is not None:
            _cancelled(cancel)
            if time.monotonic() >= end:
                if count:
                    return b"", True  # 決められないので、取りかけを残してつなぎ直す
                break
        more, interrupted = _incoming(src)
        chunk, ended = chunk + more, not more or interrupted
    # 区切りのある応答（chunked）は、途中で切れたのか、そこまでで全部なのかが分かる
    whole = ended and not interrupted and "chunked" in headers.get("Transfer-Encoding", "").lower()
    if (chunk.lstrip(b"\xef\xbb\xbf \t\r\n")[:20].lower().startswith(_PAGE_STARTS)
            or len(chunk) > artifact.size or whole and len(chunk) < artifact.size):
        raise ModelBlockedError("配布元の応答とモデルの範囲が一致しません。")
    if ended and len(chunk) < count:
        return b"", interrupted
    return chunk, interrupted


def _partial_path(path: Path) -> Path:
    """取りかけの置き場。照合を通るまで最終の名前にせず、中止・失敗のあとも残して次に続きから使う。"""
    return path.with_name(path.name + ".part")


def _usable_partial(part: Path, artifact) -> int:
    """続きに使える取りかけの長さ。無い・大きすぎる・リンクなど、使えないときは 0。"""
    try:
        info = part.lstat()
    except FileNotFoundError:
        return 0
    if not stat.S_ISREG(info.st_mode) or info.st_nlink > 1 or _is_alias(info):  # リンクの数を答えない（0）ドライブもある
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


FETCHING = ".moviemaker-fetching-"  # 取得の途中の印の名前の始まり。モデルの置き場（root）の直下に、取得ごとに別の名前で置く


def _fetch_marks(root) -> list:
    """root に置かれた、取得の途中の印。異常終了で残った物も入る。"""
    try:
        with os.scandir(root) as found:
            return [Path(entry.path) for entry in found
                    if entry.name.startswith(FETCHING) and entry.is_file(follow_symlinks=False)]
    except OSError:
        return []


def _mark_held(mark) -> bool:
    """印を、取得の処理が持っているか。読めない印は、持っていると見る（取得の途中のモデルを、使っていない物と間違えない）。"""
    try:
        with open(mark, "rb") as file:
            return not _lock_partial(file.fileno())
    except FileNotFoundError:
        return False
    except OSError:
        return True


def fetching(root) -> bool:
    """root のモデルを、どこかの画面かアプリが取得しているか。取得の前と後の、照合の間も含む。"""
    return any(_mark_held(mark) for mark in _fetch_marks(root))


def drop_left_marks(root):
    """異常終了で残った印を消す。取得の処理が持っている印には触らない。"""
    for mark in _fetch_marks(root):
        if not _mark_held(mark):
            with suppress(OSError):
                mark.unlink()


def _new_mark(root):
    """印を作り、ロックして返す。ほかの処理が、印を調べるために一瞬だけロックすることがあるので、だめなら別の名前で作り直す。"""
    for _ in range(5):
        path = root / f"{FETCHING}{uuid.uuid4().hex[:8]}"
        file = os.fdopen(os.open(path, os.O_RDWR | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0), 0o644), "r+b")
        try:
            if _lock_partial(file.fileno()) and os.path.lexists(path):  # ロックの前に、残り物として消されていないか
                return path, file
        except BaseException:
            file.close()
            raise
        file.close()
        with suppress(OSError):
            path.unlink()
    return None


class _FetchMark:
    """取得の始めから終わりまで、root に置く印。「片付け」が、照合の間も、このモデルを消さないようにするため。

    取りかけ（.part）のロックだけでは足りない。大きいモデルの照合は分の単位で続き、その間は取りかけを開いていない。
    1 つの印を共有せず、取得ごとに作る。2 つの画面が同じモデルを取得しても、先に終わった方が、もう片方の印を消さない。
    """

    def __init__(self, root, files):
        self.root, self.files, self.held = root, files, None

    def take(self, make=False):
        """印を置く。make でなければ、まだ無い root は作らない（消される物が無く、断る保存先には何も残さない）。

        印を作れない置き場でも、取得は止めない。"""
        if self.held is not None:
            return
        with suppress(OSError, ModelStoreError):
            for item in self.files:
                _location(self.root, item)  # 途中がリンクの置き場には、何も作らない
            if make:
                self.root.mkdir(parents=True, exist_ok=True)
            if self.root.is_dir():
                drop_left_marks(self.root)
                self.held = _new_mark(self.root)

    def __enter__(self):
        self.take()
        return self

    def __exit__(self, *_):
        if self.held is None:
            return
        path, file = self.held
        file.close()  # Windows では、開いたままのファイルを消せない
        with suppress(OSError):
            path.unlink()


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
            if info.st_size > artifact.size or not stat.S_ISREG(info.st_mode) or info.st_nlink > 1:
                part.unlink()
    fd = os.open(part, os.O_RDWR | os.O_CREAT | getattr(os, "O_BINARY", 0)
                 | getattr(os, "O_NOFOLLOW", 0), 0o600)
    dst = os.fdopen(fd, "r+b")
    try:
        mine = _lock_partial(fd)
        if mine:
            # 印を取るまでの間に、ほかの画面が完成させて片付けていないか
            now, current = os.fstat(fd), part.lstat()
            # Windows では、開いているファイルの名前は変えられないので、ここに在れば自分の物。番号の答え方が
            # 揃わないドライブがあるので、比べない
            mine = (WINDOWS and not _is_alias(current) or os.path.samestat(now, current)) and now.st_nlink <= 1
    except FileNotFoundError:
        mine = False
    except BaseException:
        dst.close()
        raise
    if not mine:
        dst.close()
        raise _busy_elsewhere(part)
    return dst


def _publish(tmp: Path, path: Path, cancel, tell=lambda: None):
    """照合を通った取りかけを、最終の名前にする。

    Windows では、別の画面、ウイルス対策、検索の索引が同じ取りかけを開いている間、名前の変更が
    共有違反（PermissionError）で断られる。相手が閉じるまで待ってやり直す（_held）。
    それでも変えられないときは、誰が開いているかは分からないので、原因を 1 つに決めずに、
    取得した分が残ることと、次にすることを伝える（取りかけは完成したまま残り、次は通信なしで終わる）。
    """
    return _held(lambda: commit_new_file(tmp, path), cancel, tell, path.parent,
                 "このファイルを、別の画面かほかのアプリ（ウイルス対策など）が使っているため、保存を終えられませんでした: "
                 f"{path.name}。取得した分は残っています。"
                 "少し待ってから、もう一度「ダウンロード」を押してください。")


def _check_free(root, artifact, cancel, tell=lambda: None):
    """ファイルを照合する。ウイルス対策などが開いている間は待つ。"""
    path = root / artifact.path
    return _held(lambda: _check(root, artifact, cancel), cancel, tell, path.parent,
                 f"取得したファイルを、ほかのアプリ（ウイルス対策など）が使っているため、照合できませんでした: {path}。"
                 "取得した分は残っています。少し待ってから、もう一度「ダウンロード」を押してください。" + _HELD_FIX)


def _check_all(root, files, progress, cancel):
    """files を全部照合する。待っていることを知らせたファイルは、使えるようになったら知らせを消す。"""
    states, told = [], []
    for item in files:
        states.append(_check_free(root, item, cancel, lambda: told.append(_tell(progress, item, HOLD_NOTE, item.size))))
        if told:
            told.clear()
            _tell(progress, item, "", item.size)
    return tuple(states)


ASIDE = ".broken"  # 壊れたファイルの名前の後ろに付ける印


def set_aside(path: Path, check=lambda: None, tell=lambda: None) -> Path:
    """壊れたファイルを、消さずに、同じフォルダーの中で名前だけ変えて、取り直せるようにする。変えたあとの場所を返す。

    利用者が置いた物かもしれないので、前に残した物も上書きしない。
    check は、中止されたら例外を出す関数。tell は、ほかのアプリが閉じるのを待っていることを知らせる関数。
    書けない場所では、待たずに PermissionError を出す。
    """
    target, count = path.with_name(path.name + ASIDE), 1
    while os.path.lexists(target):
        count += 1
        target = path.with_name(f"{path.name}{ASIDE}-{count}")
    _held(lambda: os.rename(path, target), check, tell, path.parent,
          f"壊れたファイルを、ほかのアプリ（ウイルス対策など）が使っているため、取得し直せませんでした: {path}。"
          "少し待ってから、もう一度「ダウンロード」を押してください。")
    return target


def aside_note(paths) -> str:
    """set_aside で残したファイルの場所と、消してよいことの説明。"""
    return f"壊れたファイルは、消さずに、名前の後ろに「{ASIDE}」を付けて残してあります。使わないので、消してかまいません: {paths[0]}" + (
        f"、ほか {len(paths) - 1} 件" if len(paths) > 1 else "")


def _open_from(artifact, start, opener, resume, cancel, busy=None):
    """start からの続きを開く。(応答, 続きか) を返し、配布元が Range に応じなければ最初から開く。busy は、混雑で待つ前に呼ぶ。"""
    if start:
        try:
            return _open_busy_aware(lambda: resume(artifact, start), cancel, busy), True
        except ModelRangeError:
            pass
        except HTTPError as exc:
            if exc.code != 416:
                raise
            # 断られた応答の後始末。通信の失敗と、中身の無い応答（閉じる物が無い）だけを見逃す。
            with suppress(OSError, HTTPException, AttributeError, KeyError):
                exc.close()
    return _open_busy_aware(lambda: opener(artifact), cancel, busy), False


def _line_failure(error, name, worked, kept):
    """通信の失敗の文。worked は、この取得で 1 度でも受け取れたか。中継サーバーの名前は書かない。"""
    refusal = net_route.refusal(error)
    if refusal == "login":
        return (f"会社や学校の中継サーバー（プロキシ）が、ユーザー名とパスワードを求めたため、取得できませんでした: {name}。"
                f"{OTHER_WAY}{kept}")
    if refusal == "tls":
        return (f"通信の相手が正しいかを、証明書で確かめられなかったため、取得を止めました: {name}。"
                "PC の日付と時刻が合っているかを確かめてください。会社や学校の PC なら、通信を検査する仕組みの証明書が"
                f"要ることがあるので、管理者に聞いてください。{OTHER_WAY}{kept}")
    blocked = "" if worked else f"。ほかのサイトは開けるのに進まないときは、この回線が配布元を止めていることがあります。{OTHER_WAY}"
    return f"通信に失敗しました: {name}。{_RETRY_LEAD}{kept}{blocked.removesuffix('。')}"


def _stage_one(root, state, opener, progress, cancel, resume=None, line=None):
    """1 つのファイルを取得する。line は、この取得で通信ができた印（ファイルをまたいで渡す）。

    一度つながったあとの切断は、回線の側の一時的な物とみなしてつなぎ直す。初めからつながらないときは、すぐに伝える。
    """
    line = {"worked": False} if line is None else line
    pace = line.setdefault("pace", lanes.Pace())
    path = state.path
    artifact = state.artifact
    _cancelled(cancel)
    path.parent.mkdir(parents=True, exist_ok=True)
    _location(root, artifact)
    tmp = _partial_path(path)
    held = []  # ほかのアプリを待っていることを知らせた印。使えるようになったら、知らせを消す

    def tell_held(done=artifact.size):
        held.append(True)
        _tell(progress, artifact, HOLD_NOTE, done)
    try:
        dst = _held(lambda: _open_partial(tmp, artifact, _shown(root, tmp)), cancel, lambda: tell_held(0), tmp.parent,
                    f"取りかけのファイルを、ほかのアプリ（ウイルス対策など）が使っているため、続きを取得できませんでした: {tmp}。"
                    "取得した分は残っています。少し待ってから、もう一度「ダウンロード」を押してください。" + _HELD_FIX)
        if held:
            held.clear()
            _tell(progress, artifact, "", 0)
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
            # 進んだかは、これまでの一番先より先へ行けたかで見る。最初から取り直す配布元で、同じ所で切れ続けても終わるように
            best = stalls = 0
            cut_told = busy_told = False
            under = ""  # 混雑の待ちが済んだら戻す知らせ（取り直している理由）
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
            best = count

            def again():
                """つなぎ直す前に待つ。進まないまま、決めた回数を使い切っていれば False。"""
                nonlocal stalls, cut_told, busy_told
                if stalls >= MAX_RANGE_RETRIES:
                    return False
                wait = STALL_WAITS[min(stalls, len(STALL_WAITS) - 1)]
                stalls += 1
                if wait and not cut_told:
                    cut_told = True
                    busy_told = False  # 混雑の文は、切れた知らせに替わった
                    _tell(progress, artifact, CUT_NOTE, count)
                _wait(wait, cancel)
                return True

            def tell_busy(wait):
                # 切れた知らせは、この文に替わる。待ちが済んだあとにまた切れたら、伝え直す
                nonlocal busy_told, cut_told
                busy_told, cut_told = True, False
                _tell(progress, artifact, busy_note(wait), count)

            while True:
                while count != artifact.size:
                    _cancelled(cancel)
                    wide = resume is not None and count > 0 and pace.lanes_for(artifact.size - count)
                    pace.begin()
                    try:
                        stream, continued = (
                            (lanes.Lanes(lambda at: _straight(resume, artifact, at), _incoming, count, artifact.size, pace.piece(),
                                         lambda: _cancelled(cancel)), True) if wide else
                            _open_from(artifact, count, opener, resume, cancel, tell_busy))
                    except (OSError, HTTPException) as exc:
                        if resume is None or not line["worked"] or not _is_cut(exc) or not again():
                            raise
                        continue
                    if busy_told:
                        busy_told = False
                        _tell(progress, artifact, under, count)
                    with stream as src:
                        _cancelled(cancel)
                        first = None if continued else _first(src, artifact, count, cancel)
                        if first and (first[0] or not count):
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
                        # 分けて速くなるのは、配布元からの通信だけ。Windows の仕組み（curl）は、1 本ごとに別のプログラムが動くので分けない
                        # 途中からの取得に応じると言わない配布元では、つなぎ直すと最初からになるので、1 本のまま続ける
                        measured = wide or resume is not None and isinstance(src, HTTPResponse) and (
                            src.status == 206 or src.headers.get("Accept-Ranges", "").lower() == "bytes")
                        changing = False
                        while True:
                            if first is None:  # 届いた分は、書いてから止める
                                _cancelled(cancel)
                            chunk, interrupted = first or _incoming(src)
                            first = None
                            if chunk:
                                line["worked"] = True
                                count += len(chunk)
                                if count > artifact.size:
                                    discard = True
                                    raise ModelStoreError(f"モデルの容量が一致しません: {path.name}")
                                dst.write(chunk)
                                sha.update(chunk)
                                if count > best:
                                    best, stalls = count, 0
                                    if cut_told:
                                        cut_told = False
                                        _tell(progress, artifact, "", count)
                                if progress is not None:
                                    progress(artifact, count, artifact.size)
                                if measured and pace.change(len(chunk), artifact.size - count, wide):
                                    changing = True
                                    break
                            if interrupted or not chunk:
                                break
                    if count == artifact.size:
                        break
                    if changing:
                        continue
                    if wide:
                        pace.failed()
                        continue
                    if resume is None or not count and not line["worked"] or not again():
                        raise ModelStoreError(f"モデルの取得が途中で止まりました: {path.name}。{_RETRY_LEAD}"
                                              f"{KEPT_BOTH if count else KEPT_VERIFIED}")
                if hmac.compare_digest(sha.hexdigest(), artifact.sha256):
                    break
                if not carried:
                    discard = True
                    raise ModelStoreError(f"モデルの容量または SHA-256 が一致しません: {path.name}")
                # 壊れていたのは取りかけなので、押し直しを求めず、このファイルだけを最初から取り直す。
                # carried を下ろすので、取り直した物の照合が落ちたら、繰り返さずに失敗で返る
                carried = False
                sha = hashlib.sha256()
                count = best = stalls = 0
                dst.seek(0)
                dst.truncate()
                note = getattr(progress, "note", None)
                if note is not None:
                    under = REFETCH_NOTE
                    note(artifact, REFETCH_NOTE)
                if progress is not None:
                    progress(artifact, 0, artifact.size)
            dst.flush()
            os.fsync(dst.fileno())
        _cancelled(cancel)
        _location(root, artifact)
        # Atomic no-replace publication. If a file appeared, never replace it.
        try:
            _publish(tmp, path, cancel, tell_held)
            if held:
                _tell(progress, artifact, "", artifact.size)
        except FileNotFoundError:
            # 照合のために閉じてから名前を変えるまでの間に、別の画面が同じ取りかけを完成させると、取りかけは無くなる
            if _check_free(root, artifact, cancel, tell_held).status != "verified":
                raise
        except FileExistsError:
            discard = True
            if _check_free(root, artifact, cancel, tell_held).status != "verified":
                raise ModelStoreError(f"既存ファイルがあるため上書きしません: {path.name}") from None
        discard = True
    except ModelBlockedError as exc:
        # 制限の画面を、モデルの代わりに返す回線
        raise ModelStoreError(f"{path.name} の代わりに、別の物が返ってきました（{str(exc).rstrip('。')}）。"
                              f"この回線が、モデルの配布元を止めているようです。{OTHER_WAY}{kept()}") from None
    except HTTPError as exc:
        if exc.code in (403, 451):
            raise ModelStoreError(f"取得を断られました（HTTP {exc.code}）: {path.name}。"
                                  f"会社や学校の回線が、モデルの配布元を止めていることがあります。{OTHER_WAY}{kept()}") from None
        if exc.code in (429, 503):
            # 接続はできているが、配布元が回数制限や混雑で断っている。接続を疑わせず、待つよう伝える
            raise ModelStoreError(f"配布元が混み合っているため、取得を断られました（HTTP {exc.code}）: {path.name}。"
                                  f"数分待ってから、もう一度「ダウンロード」を押してください。{kept()}") from None
        raise ModelStoreError(f"配布元からファイルを受け取れませんでした（HTTP {exc.code}）: {path.name}。"
                              f"時間をおいて、もう一度「ダウンロード」を押してください。{kept()}") from None
    except _CUTS as exc:
        # 接続後の応答待ちで切れたときは URLError に包まれずに届くので、まとめて通信の失敗として扱う
        raise ModelStoreError(_line_failure(exc, path.name, line["worked"], kept())) from None
    except OSError as exc:
        if _is_cut(exc):
            raise ModelStoreError(_line_failure(exc, path.name, line["worked"], kept())) from None
        if exc.errno != errno.ENOSPC:
            raise
        # 取りかけが保存先を使ったまま残るので、どこにあるかと、空きを作る手段を伝える
        note = _partial_note(partial_files(root, (artifact,))) if kept() == KEPT_BOTH else ""
        raise ModelStoreError(f"保存先の空き容量が足りなくなりました。{_SPACE_LEAD}{kept()}。{note}") from None
    finally:
        # 片付けられないこと（ほかのアプリが開いている）で、取得の結果を失敗に変えない。残っても、次の取得で照合する
        with suppress(FileNotFoundError, PermissionError):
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


def _write_error(root):
    """root に書けるかを、実際に書いて試す。書けないときは、その失敗を返す。試しに作った物は片付ける。

    権限の印を読むだけでは、フォルダーの保護（ウイルス対策の機能）や、読むだけの共有フォルダーで断られることが分からない。
    空きの不足はここでは見ない（足りない量を、_install_at が伝える）。
    """
    made, trial = [], root / f".moviemaker-{uuid.uuid4().hex[:8]}.tmp"
    try:
        folder = root
        while not folder.exists() and folder != folder.parent:
            made.append(folder)
            folder = folder.parent
        root.mkdir(parents=True, exist_ok=True)
        trial.write_bytes(b"0")
    except OSError as exc:
        return None if exc.errno == errno.ENOSPC else exc
    finally:
        with suppress(OSError):
            trial.unlink()
        for folder in made:
            with suppress(OSError):
                folder.rmdir()
    return None


def _refusal(root, files):
    """root に files を置けるかを、書いて試す。置けないときは、その失敗を返す。

    保存先には書けて、中のフォルダーだけが断る形（別の利用者が作ったフォルダー）もあるので、どちらも試す。
    """
    folders = dict.fromkeys([root, *((root / item.path).parent for item in files)])
    return next((error for folder in folders if (error := _write_error(folder))), None)


def _too_big_for(root, files):
    """root のドライブの形式（FAT32 など）では、files のどれかを置けないか。"""
    if all(item.size < 2**32 for item in files):
        return False
    anchor = root
    while not anchor.exists() and anchor != anchor.parent:
        anchor = anchor.parent
    return _windows_volume_format(anchor) in {"FAT", "FAT12", "FAT16", "FAT32"}


def _has_room(root, files):
    """root に、files の残りを全部置けるか。つながっていて、書けて、大きいファイルを置け、空きが足りること。何も残さない。"""
    try:
        if not Path(root.anchor).exists() or _too_big_for(root, files) or _refusal(root, files):
            return False
        anchor = root
        while not anchor.exists():
            anchor = anchor.parent
        return shutil.disk_usage(anchor).free >= _left(root, files)
    except (OSError, ModelStoreError):
        return False


def _install(root, files, opener, progress=None, cancel=None, *, resume=None):
    """files を root に取得し、照合する。root に書けなければ、代わりの場所に取得して、その場所を知らせる。

    代わりを使うのは、書けないときと、ドライブの形式で大きいファイルを置けないときだけにする。ドライブが外れているときは、
    つなげば使えるので移さない。空きが足りないときも移さない。どちらも、黙って数 GB を取り直すことになる。
    書ける場所のファイルを、ほかのアプリがつかんでいるだけのときも移さない。
    代わりの場所は、残りを全部置ける所だけを選ぶ。無ければ、もとの失敗を伝え、何も作らない。

    root が、途中まで取得した代わりの場所のことがある（settled）。もとの保存先を使えるようになっていて、
    残りがそちらの方が多くないか、代わりの場所に置ききれないときは、もとの保存先に戻す。
    """
    line = {"worked": False}
    place = getattr(progress, "place", None) or (lambda text: None)
    home = _origin(root)
    if home is None or root not in _spares(home):
        home = root
    start = root
    if home != root and not files_present(root, files) and _has_room(home, files) and (
            _left(home, files) <= _left(root, files) or not _has_room(root, files)):
        start = home
        # 控えを消すと、次からは、もとの保存先を読む。消せなくても、この回の取得は進める
        with suppress(OSError):
            _moved_from(root).unlink()
        place(back_note(home, root))
    try:
        with _FetchMark(start, files) as mark:
            return _install_at(start, files, opener, progress, cancel, resume, line, mark)
    except (OSError, _UnfitDrive) as refused:
        if isinstance(refused, OSError) and (
                refused.errno == errno.ENOSPC or not Path(start.anchor).exists() or _refusal(start, files) is None):
            raise
        spares = [spare for spare in _spares(home) if spare != start and _has_room(spare, files)]
        if not spares:
            raise
    spare = min(spares, key=lambda spare: _left(spare, files))  # 途中まで取得した所があれば、続きを使う
    with suppress(OSError):  # 控えを残せなくても、そろえば見つかる（settled）
        spare.mkdir(parents=True, exist_ok=True)
        _moved_from(spare).write_text(str(home), encoding="utf-8")
    place(moved_note(home, spare))
    with _FetchMark(spare, files) as mark:
        return _install_at(spare, files, opener, progress, cancel, resume, line, mark)


def moved_note(root, spare):
    """モデルを、決めてある保存先と違う場所に置くことの知らせ。"""
    return f"保存先（{root}）には置けないため、次の場所に保存します。\n{spare}"


def back_note(root, spare):
    """代わりの場所をやめて、決めてある保存先に戻すことの知らせ。残った物は、利用者が空きを作れるように場所を伝える。"""
    return (f"保存先（{root}）に置けるようになったため、そちらに保存します。"
            f"次の場所に残っている途中の物は、もう使わないので、消してかまいません。\n{spare}")


def _install_at(root, files, opener, progress, cancel, resume, line, mark):
    states = _borrow(_check_all(root, files, progress, cancel))
    invalid = [_shown(root, s.path) for s in states if s.status == "invalid"]
    wanted = [s.artifact for s in states if s.status != "verified"]
    if wanted and Path(root.anchor).exists() and (error := _refusal(root, wanted)):
        raise error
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
        if _too_big_for(anchor, [s.artifact for s in states if s.status == "missing"]):
            raise _UnfitDrive(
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
    mark.take(make=True)
    places = _places.set({})
    try:
        for item in states:
            if item.status == "missing":
                _stage_one(root, item, opener, progress, cancel, resume, line)
    finally:
        _places.reset(places)
    verified = _check_all(root, files, progress, cancel)
    if any(item.status != "verified" for item in verified):
        raise ModelStoreError("取得後にファイルが変わったため、確認できません。")
    return verified


def download_video_files(*, confirmed_revision: str, cache: str | Path | None = None,
                         progress=None, cancel=None) -> tuple[FileState, ...]:
    """Explicitly download only this manifest; nothing is fetched at import
    time. If a transfer is interrupted, the missing part is resumed with
    Range requests for as long as it advances; it gives up only after
    MAX_RANGE_RETRIES automatic retries in a row without a new byte. After a failure
    or a cancel the ".part" file stays, and the next call continues from it; it
    is published only after its full SHA-256 matches. When the hub
    answers 429/503, it waits (Retry-After) and retries up to MAX_BUSY_RETRIES."""
    if confirmed_revision != REVISION:
        raise ModelStoreError("公式モデルのこの版の取得を明示的に確認してください。")
    return _install(snapshot_root(cache), FILES, _official_stream, progress, cancel, resume=_official_resume)
