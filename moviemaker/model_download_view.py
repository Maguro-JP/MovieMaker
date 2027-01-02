"""公式動画モデルを明示操作で共有フォルダーに取得する。"""
from __future__ import annotations

from dataclasses import dataclass, replace
import errno
import threading
from typing import Callable

from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtGui import QKeySequence
from PySide6.QtWidgets import (
    QApplication, QCheckBox, QDialog, QFileDialog, QHBoxLayout, QLabel, QMenu, QProgressBar, QPushButton, QVBoxLayout,
)

from . import own_models, video_model_store as store
from .getting_started import _BREAK, _StatusLabel, call_attention
from .gpu_setup import awake_while
from .model_paths import shared_hub_dir
from .window_fit import keep_inside, reveal


@dataclass(frozen=True)
class DownloadProfile:
    title: str
    description: str
    revision: str
    total_bytes: int
    file_count: int
    snapshot_root: Callable
    download: Callable  # -> verified file count
    verify: Callable    # -> verified file count, offline
    consent_text: str = "保存先と通信量を確認しました"
    verified_selection: Callable | None = None
    terms_url: str | None = None
    encoder_source_url: str | None = None
    # 全ファイルを照合できたあとに続けて出す、次にすること
    ready_note: str = "AI動画の動作確認はまだです。"
    # 取得済みかを容量だけで素早く見るための一覧（空なら判定しない）
    files: tuple = ()
    # 同じ働きをする、別の版の一式（DownloadProfile）。取得を始めるときに、使える方を選ぶ（Transfer.pick）
    others: tuple = ()
    # 取得済みのほかのモデルから、通信をせずに使い回せる量を、保存先から数える関数。無ければ、使い回す物は無い
    reuse: Callable | None = None
    # 同じファイルでなくても、同じモデルの別の形（圧縮の強さや、ファイルの種類の違い）を読めるモデルの、置き場の部品
    forms: object | None = None


def wan_profile():
    def download(**kwargs):
        return sum(f.status == "verified" for f in store.download_video_files(**kwargs))

    def verify(cache, **kwargs):
        return sum(f.status == "verified" for f in store.verify_video_files(cache, **kwargs))

    return DownloadProfile(
        title="Wan 2.2 TI2V 5B (Comfy用)",
        description="Comfy用の単体ファイルです。MovieMakerのチャットでは直接使えません。"
                    "ここで取得するのはモデルだけで、MovieMakerのAI動画はまだ動作確認済みになりません。",
        revision=store.REVISION,
        total_bytes=store.TOTAL_BYTES,
        file_count=len(store.FILES),
        snapshot_root=store.snapshot_root,
        download=download,
        verify=verify,
        files=store.FILES,
    )


def ltx_profile():
    from . import ltx_model_store as ltx

    def download(**kwargs):
        ltx.download(**kwargs)
        return len(ltx._FILES)

    def verify(cache, **kwargs):
        root = ltx.snapshot_root(cache)
        return sum(store._check(root, file, kwargs.get("cancel")).status == "verified"
                   for file in ltx._FILES)

    terms = (f"https://huggingface.co/{ltx.REPOSITORY}/blob/{ltx.REVISION}"
             "/ltx-video-2b-v0.9.5.license.txt")
    return DownloadProfile("LTX-Video 0.9.5 (Diffusers)",
                           "LTX-2.5とは別の2Bモデルです。参照画像が必要です。Windows GPU生成は未検証です。",
                           ltx.REVISION, ltx.TOTAL_BYTES, len(ltx._FILES), ltx.snapshot_root,
                           download, verify, "配布元の利用条件・保存先・通信量を確認しました",
                           ltx.verified_root, terms, "https://huggingface.co/google/t5-v1_1-xxl",
                           files=ltx._FILES)


def _bundled_note(name):
    from . import bundled_models
    return "\nアプリに同梱しているので、取得しなくても使えます。" if bundled_models.ready(name) else ""


def turbo_profile():
    from . import bundled_models, turbo_model_store as model

    def download(**kwargs):
        model.download(**kwargs)
        return len(model._FILES)

    def verify(cache, **kwargs):
        root = model.snapshot_root(cache)
        return sum(store._check(root, file, kwargs.get("cancel")).status == "verified"
                   for file in model._FILES)

    return DownloadProfile("SD-Turbo", "チャットの「AI 作画」で使います。文章だけで作れて、GPU が無い PC でも動きます。Powered by Stability AI"
                           + _bundled_note(bundled_models.TURBO),
                           model.REVISION, model.TOTAL_BYTES, len(model._FILES), model.snapshot_root,
                           download, verify, "配布元の利用条件・保存先・通信量を確認しました",
                           terms_url=f"https://huggingface.co/{model.REPOSITORY}/tree/{model.REVISION}",
                           files=model._FILES)


def fine_profile():
    from . import fine_model_store as model

    def download(**kwargs):
        model.download(**kwargs)
        return len(model._FILES)

    def verify(cache, **kwargs):
        root = model.snapshot_root(cache)
        return sum(store._check(root, file, kwargs.get("cancel")).status == "verified"
                   for file in model._FILES)

    reason = model.unfit_reason()
    return DownloadProfile("きれいな絵（NitroFusion2）",
                           "チャットの「AI 作画」の絵を、顔や体の形が崩れにくいモデルで描きます。GPU が無い PC でも動きます。"
                           "文を読む部品（Qwen3 4B）と、絵に戻す部品（Z-Image-Turbo）も、いっしょに取得します。どれも Apache License 2.0 です。"
                           + (f"\n{reason}取得しても使われません。" if reason else ""),
                           model.REVISION, model.TOTAL_BYTES, len(model._FILES), model.snapshot_root,
                           download, verify, "配布元の利用条件・保存先・通信量を確認しました",
                           terms_url=f"https://huggingface.co/{model.REPOSITORY}/blob/{model.REVISION}/LICENSE",
                           files=model._FILES)


def writer_profile():
    from . import writer_model_store as model

    def download(**kwargs):
        model.download(**kwargs)
        return len(model._FILES)

    def verify(cache, **kwargs):
        root = model.snapshot_root(cache)
        return sum(store._check(root, file, kwargs.get("cancel")).status == "verified"
                   for file in model._FILES)

    return DownloadProfile("Qwen3 0.6B", "短編の脚本と、チャットの「相談」で使います。GPU が無い PC でも動きます。",
                           model.REVISION, model.TOTAL_BYTES, len(model._FILES), model.snapshot_root,
                           download, verify, "配布元の利用条件・保存先・通信量を確認しました",
                           terms_url=f"https://huggingface.co/{model.REPOSITORY}/tree/{model.REVISION}",
                           files=model._FILES)


def translator_profile():
    from . import translator_model_store as model

    # 前の版で取得した物があれば、その一式を数える（取り直しに見せない）
    try:
        files = model.wanted(model.snapshot_root())
    except store.ModelStoreError:
        files = model._FILES
    other = model._FULL_FILES if files is model._FILES else model._FILES
    return replace(_translator_set(files), others=(_translator_set(other),))


def _translator_set(files):
    """翻訳モデルの、files の一式（16 ビットか、前の版の 32 ビット）。画面が数える物と、取得する物を、同じ一式にする。"""
    from . import bundled_models, translator_model_store as model

    def download(**kwargs):
        model.download(files=files, **kwargs)
        return len(files)

    def verify(cache, **kwargs):
        root = model.snapshot_root(cache)
        return sum(store._check(root, file, kwargs.get("cancel")).status == "verified"
                   for file in files)

    source = f"https://huggingface.co/{model.REPOSITORY}/tree/{model.REVISION}"
    return DownloadProfile(
        "日本語指示の翻訳モデル（OPUS-MT）",
        "日本語の指示をこのPC内で英語へ変換します。英語の指示には不要です。"
        "動画モデルとは別に取得できます。"  # 大きさは下の行が出す。2 か所に書くと、言い方がずれる
        + _bundled_note(bundled_models.TRANSLATOR),
        model.REVISION, model.TOTAL_BYTES if files is model._FILES else sum(item.size for item in files), len(files), model.snapshot_root,
        download, verify, "配布元・保存先・通信量を確認しました",
        terms_url=source,
        ready_note="取得済みの動画モデルに日本語で指示を送ると、自動でこの翻訳モデルを使います。",
        files=files,
    )


def wan_a14b_profile(cache=None):
    from . import wan_a14b_model_store as model
    return _a14b_profile(model, cache)


def wan_i2v_profile(cache=None):
    from . import wan_i2v_model_store as model
    return _a14b_profile(model, cache)


def _a14b_profile(model, cache):
    try:
        files, sets = model.wanted(cache), model.download_sets(model.snapshot_root(cache))
    except (OSError, store.ModelStoreError):
        files, sets = model._FILES, (model._FILES, model._FULL_FILES)
    # この PC にある重みを使うときは、足りない分だけが、2 つの一式になる。文を読む部品もあれば、2 つは同じ物になる
    return replace(_wan_a14b_set(files, model), others=tuple(_wan_a14b_set(one, model) for one in sets if one != files))


def renewed(profile, cache):
    """この PC にある重みを使うと決めたあとの、取得する物の一覧。"""
    return _a14b_profile(profile.forms, cache) if profile.forms else profile


def _wan_a14b_set(files, model):
    """Wan 2.2 A14B の、files の一式。文を読む部品だけが違い、取得済みのモデルから使い回せる方を取得する。"""
    from . import wan_a14b
    picture = model.INPUTS > 16

    def download(**kwargs):
        model.download(files=files, **kwargs)
        return len(files)

    def verify(cache, **kwargs):
        root = model.snapshot_root(cache)
        return sum(store._check(root, file, kwargs.get("cancel")).status == "verified"
                   for file in files)

    return DownloadProfile("Wan 2.2 I2V A14B" if picture else "Wan 2.2 T2V A14B",
                           ("チャットの画像→動画で使います。選んだ資料絵が、最初のコマになります。" if picture else
                            "チャットの文章→動画と、短編で使います。参照画像は不要です。") + "NVIDIA の GPU が必要で、" + wan_a14b.MEMORY
                           + "圧縮した重み（Q4_K_M）と、4 回の計算で仕上げる差分の重み（Lightning）を取得します。どれも Apache License 2.0 です。"
                           "取得済みの Wan のモデルと同じ部品は、取得せずに使い回します。日本語の指示には取得済み翻訳モデルが必要です。実GPU生成は未検証です。",
                           model.REVISION, model.TOTAL_BYTES if files is model._FILES else sum(item.size for item in files), len(files),
                           model.snapshot_root, download, verify, "配布元の利用条件・保存先・通信量を確認しました",
                           model.select_root, f"https://huggingface.co/{model.REPOSITORY}/tree/{model.REVISION}", files=files, reuse=model.held, forms=model)


def h3_profile():
    from . import minimax_h3, minimax_h3_model_store as model

    def download(**kwargs):
        model.download(**kwargs)
        return len(model._FILES)

    def verify(cache, **kwargs):
        root = model.snapshot_root(cache)
        return sum(store._check(root, file, kwargs.get("cancel")).status == "verified"
                   for file in model._FILES)

    reason = minimax_h3.blocked()
    return DownloadProfile("MiniMax H3（お試し）",
                           "チャットの画像→動画で使います。選んだ資料絵が、最初のコマになります。" + minimax_h3.UNTRIED
                           + "\n取得する物: モデル 約 44.6 GB と、動かす道具（stable-diffusion.cpp）約 1 GB。空きは約 48 GB 要ります。"
                           "\n要る PC: Windows と NVIDIA の GPU（VRAM 8 GB 以上を推奨）。メモリーは 32 GB 以上を勧めます。"
                           f"\n利用条件の要点: {minimax_h3.REGIONS}作った動画を公開するときは、AI で作った物だとはっきり示してください。"
                           f"条件の全文: {model.LICENSE_URL}"
                           + (f"\n{reason}取得しても、この PC では動きません。" if reason else ""),
                           model.REVISION, model.TOTAL_BYTES, len(model._FILES), model.snapshot_root,
                           download, verify, "利用条件を読み、使える地域にいることと、\n保存先・通信量を確認しました",
                           model.verified_root, model.LICENSE_URL, files=model._FILES,
                           ready_note="「このモデルを使う」を押すと、チャットで使えます。" + minimax_h3.UNTRIED)


def wan21_diffusers_profile():
    from . import wan21_model_store as model

    def download(**kwargs):
        model.download(**kwargs)
        return len(model._FILES)

    def verify(cache, **kwargs):
        root = model.snapshot_root(cache)
        return sum(store._check(root, file, kwargs.get("cancel")).status == "verified"
                   for file in model._FILES)

    source = f"https://huggingface.co/{model.REPOSITORY}/tree/{model.REVISION}"
    return DownloadProfile("Wan 2.1 T2V 1.3B (Diffusers)",
                           "チャットの文章→動画専用です。参照画像は不要です。日本語の指示には取得済み翻訳モデルが必要です。実GPU生成は未検証です。",
                           model.REVISION, model.TOTAL_BYTES, len(model._FILES), model.snapshot_root,
                           download, verify, "配布元の利用条件・保存先・通信量を確認しました",
                           model.verified_root, source, files=model._FILES)


def wan22_diffusers_profile():
    from . import wan22_model_store as model

    def download(**kwargs):
        model.download(**kwargs)
        return len(model._FILES)

    def verify(cache, **kwargs):
        root = model.snapshot_root(cache)
        return sum(store._check(root, file, kwargs.get("cancel")).status == "verified"
                   for file in model._FILES)

    source = f"https://huggingface.co/{model.REPOSITORY}/tree/{model.REVISION}"
    return DownloadProfile("Wan 2.2 TI2V 5B (Diffusers)",
                           "チャット用の一式です。参照画像が必要です。日本語入力には別途取得済みの翻訳モデルが必要です。GPU生成は未検証です。",
                           model.REVISION, model.TOTAL_BYTES, len(model._FILES), model.snapshot_root,
                           download, verify, "配布元の利用条件・保存先・通信量を確認しました",
                           model.verified_root, source, files=model._FILES)


def vace_profile():
    from . import vace_model_store as model

    def download(**kwargs):
        model.download(**kwargs)
        return len(model._FILES)

    def verify(cache, **kwargs):
        root = model.snapshot_root(cache)
        return sum(store._check(root, file, kwargs.get("cancel")).status == "verified"
                   for file in model._FILES)

    source = f"https://huggingface.co/{model.REPOSITORY}/tree/{model.REVISION}"
    return DownloadProfile("Wan VACE 1.3B (Diffusers)",
                           "チャットではNVIDIA GPU用です。短編と動画編集のCPU試作でも使います。参照画像が必要です。日本語の指示には取得済み翻訳モデルが必要です。実GPU生成は未検証です。",
                           model.REVISION, model.TOTAL_BYTES, len(model._FILES), model.snapshot_root,
                           download, verify, "配布元の利用条件・保存先・通信量を確認しました",
                           model.verified_root, source, files=model._FILES)


def _partials(profile, cache):
    """前の取得の中止・失敗で残った取りかけ（容量だけを見る。中身は読まない）。"""
    if not cache or not profile.files:
        return ()
    try:
        return store.partial_files(profile.snapshot_root(cache), profile.files)
    except (OSError, store.ModelStoreError):
        return ()


def remaining(profile, cache):
    """これから取得する量。そろったファイルと、続きに使える取りかけの分を引く。"""
    left = sum(item.size for item in profile.files)
    if not cache:
        return left - sum(item.size for item in own_models.usable(profile.files))
    try:
        root = profile.snapshot_root(cache)
        lacking = [item for item in profile.files if not store.files_present(root, (item,))]
        left = sum(item.size for item in lacking)
    except (OSError, store.ModelStoreError):
        return left  # 置き場を読めないときは、全部を取得する物として、大きさを見せる
    # ほかのアプリの置き場にある物は、取得せずに使う（Transfer.own_files）
    own = {item.sha256 for item in own_models.usable(lacking)}
    rest = tuple(item for item in profile.files if item.sha256 not in own)
    reused = profile.reuse(cache, rest) if profile.reuse else 0
    left -= sum(item.size for item in lacking if item.sha256 in own)
    return max(0, left - reused - sum(size for _, size in _partials(replace(profile, files=rest), cache)))


def choose_local_folder(parent):
    """別の PC で取得した物のフォルダーを、利用者に選ばせる。選ばなければ空。"""
    return QFileDialog.getExistingDirectory(parent, "別の PC で取得したモデルのフォルダーを選ぶ")


class Transfer(QThread):
    # どちらも、ファイルは保存先から見た場所（フォルダーを含む）で渡す。一覧には、フォルダーだけが違う同じ名前のファイルがある
    progress = Signal(str, object, object)
    # 照合の進み（ファイルの場所、読んだ量、大きさ）。百分率が変わったときだけ
    checking = Signal(str, object, object)
    # 取得の途中で、進み具合に添えて伝えること（ファイルの場所、文）
    note = Signal(str, str)
    result = Signal(object, str)
    # 合わないファイルの名前を変えて残したこと（文）。replacing のときだけ
    aside = Signal(str)
    # 決めてある保存先に置けず、別の場所に取得すること（文）
    place = Signal(str)
    # 画面が見せていた物とは別の一式を使うこと（DownloadProfile）。大きさと進み具合を、こちらで数え直す
    picked = Signal(object)

    def __init__(self, cache, download, parent, profile=None, selecting=False, *, replacing=False, source=None, fallback=False):
        """replacing は、公式の物と合わないファイルを、名前を変えて残し、その分を取得し直すか。

        source は、通信の代わりに使う、別の PC で取得した物のフォルダー。fallback は、そこにそろっていないときに、通信で取得するか。"""
        super().__init__(parent)
        self.replacing = replacing
        self.source, self.fallback = source, fallback
        self.cache = cache
        self.download = download
        self.profile = profile or wan_profile()
        self.selecting = selecting
        self.cancel = threading.Event()
        self.cancelled = False
        self._checked = None

    def local_files(self):
        """通信の代わりに使うファイル。通信で取得するときは None。足りなければ、写し始める前に、足りない物を全部伝える。

        別の版の一式でもよい物は、どちらかがそろえば使う。前の版で取得した PC から写す人を、断らないため。
        """
        sets = (self.profile, *self.profile.others)
        if self.source is None:
            if self.profile.forms:
                own_models.adopt(self.profile.forms, self.cache)
                if (fresh := renewed(self.profile, self.cache)).files != self.profile.files:
                    self.profile, sets = fresh, (fresh, *fresh.others)
                    self.picked.emit(fresh)
            self.pick(sets)
            return None
        local = store.LocalFiles(self.source, [item for one in sets for item in one.files], self.cancel.is_set)
        absent = {one.files: store.lacking(one.snapshot_root(self.cache), one.files, local) for one in sets}
        if ready := [one for one in sets if not absent[one.files]]:
            self.pick(ready)
            return local
        if self.fallback:
            self.pick(sets)
            return None
        raise store.ModelStoreError(store.absent_note(min(absent.values(), key=len)))

    def own_files(self):
        """この PC の、ほかのアプリの置き場にある、足りない物と同じファイル。中身まで確かめるので、大きい物では数分かかる。"""
        root = self.profile.snapshot_root(self.cache)
        lacking = [item for item in self.profile.files if item.size >= own_models.SMALLEST and not store.files_present(root, (item,))]
        found = own_models.matching(lacking) if lacking else []
        if not found:
            return None
        return store.OwnFiles(found, lacking, self.cancel.is_set, lambda path: self.checking.emit(path.name, 0, 1))

    def pick(self, sets):
        """sets のうち、残りのいちばん少ない一式を取得する。途中で壊れた物が見つかっても、終わるまで替えない。

        途中で替えると、画面が数える物と取得する物がずれ、進み具合が動かなくなる。
        """
        best = min(sets, key=lambda one: remaining(one, self.cache)) if len(sets) > 1 else sets[0]
        if best is not self.profile:
            others = tuple(one for one in (self.profile, *self.profile.others) if one is not best)
            self.profile = replace(best, others=others)
            self.picked.emit(self.profile)

    def report_check(self, entry, done, size):
        """大きいファイルの照合は分の単位で続く。何も出さないと、100% のまま終わらないように見える。"""
        at = entry.path, done * 100 // size
        if at != self._checked:
            self._checked = at
            self.checking.emit(entry.path, done, size)

    @awake_while
    def run(self):
        with store.telling_check(self.report_check):
            self._run()

    def _run(self):
        try:
            if self.selecting:
                files = self.profile.verified_selection(self.cache, cancel=self.cancel.is_set)
            elif self.download:
                def report(entry, done, total):
                    self.progress.emit(entry.path, done, total)
                report.note = lambda entry, text: self.note.emit(entry.path, text)
                report.place = self.place.emit
                local = self.local_files()
                own = None if local else self.own_files()

                def fetch():
                    with store.using_local(local), store.using_own(own):
                        return self.profile.download(
                            confirmed_revision=self.profile.revision, cache=self.cache, cancel=self.cancel.is_set,
                            progress=report,
                        )
                try:
                    files = fetch()
                except store.ModelInvalidError as exc:
                    if not self.replacing:
                        raise
                    aside = [store.set_aside(path, lambda: store._cancelled(self.cancel.is_set),
                                             lambda: self.aside.emit(store.HOLD_NOTE)) for path in exc.paths]
                    self.aside.emit(store.aside_note(aside))
                    # 大きさだけが合っていた壊れたファイルは、照合して初めて、選んだフォルダーに無くて困る物だと分かる
                    if local and (absent := store.lacking(self.profile.snapshot_root(self.cache), self.profile.files, local)):
                        if not self.fallback:
                            raise store.ModelStoreError(store.absent_note(absent)) from None
                        local = None
                    files = fetch()
            else:
                if self.profile.forms and self.profile.forms.readiness(self.profile.snapshot_root(self.cache)) in ("verified", "check", "own"):
                    self.profile.forms.verified_root(self.cache, cancel=self.cancel.is_set)
                    self.profile = renewed(self.profile, self.cache)
                    self.picked.emit(self.profile)
                    files = self.profile.file_count
                else:
                    files = self.profile.verify(self.cache, cancel=self.cancel.is_set)
            if self.profile.forms:
                store._cancelled(self.cancel.is_set)
        except store.ModelDownloadCancelled:
            self.cancelled = True
            self.result.emit(None, "")
        except PermissionError as exc:
            # 保存先に書けないとき（管理者だけが書ける場所など）は、OS の文ではなく直し方を出す
            where = exc.filename or self.cache
            self.result.emit(None, f"保存先に書き込めません: {where}\n"
                                   "書き込めるディレクトリを環境変数 LLM_HOME に指定するか、AtelIer の設定でモデルの置き場を選び直してから、もう一度お試しください。")
        except OSError as exc:
            # OS の英語の文（[Errno 28] など）をそのまま見せず、何をすればよいかを出す
            if exc.errno == errno.ENOSPC:
                # 取りかけが残っているときだけ、続きから取れると伝える
                kept = store.KEPT_BOTH if _partials(self.profile, self.cache) else store.KEPT_VERIFIED
                self.result.emit(None, f"保存先の空き容量が足りなくなりました。{store._SPACE_LEAD}{kept}。")
            else:
                where = exc.filename or self.cache
                self.result.emit(None, f"ファイルの読み書きに失敗しました: {where}\n"
                                       f"保存先のドライブがつながっているか確かめて、もう一度お試しください（エラー番号 {exc.errno}）。")
        except Exception as exc:
            self.result.emit(None, str(exc) or type(exc).__name__)
        else:
            self.result.emit(files, "")


class _PlaceLabel(_StatusLabel):
    """場所を選んで写せる文。写した文には、折り返しの印を入れない（印が入ると、貼り付けた場所を開けない）。"""

    def __init__(self):
        super().__init__("")
        self.setObjectName("")
        self.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)

    def copy(self):
        if self.hasSelectedText():
            QApplication.clipboard().setText(self.selectedText().replace(_BREAK, "").replace("\u2029", "\n"))

    def keyPressEvent(self, event):
        if event.matches(QKeySequence.StandardKey.Copy):
            self.copy()
        else:
            super().keyPressEvent(event)

    def contextMenuEvent(self, event):
        menu = QMenu(self)
        menu.addAction("コピー", self.copy).setEnabled(self.hasSelectedText())
        menu.addAction("すべて選択", lambda: self.setSelection(0, len(super(_PlaceLabel, self).text())))
        menu.exec(event.globalPos())


class ModelDownloadView(QDialog):
    def __init__(self, parent=None, *, cache=None, profile=None):
        super().__init__(parent)
        self.setWindowTitle("モデルの取得  |  MovieMaker")
        self.resize(560, 335)
        keep_inside(self)
        self.profile = profile or wan_profile()
        self.cache = cache if cache is not None else shared_hub_dir()
        self.worker = None
        self.state = (None, "")
        self._selecting = False
        self._notes = {}
        self._moved = ""  # 決めてある保存先に置けず、別の場所に取得したことの知らせ
        self._progress_lines = None
        self.selected_folder = None
        layout = QVBoxLayout(self)
        title = QLabel(self.profile.title, objectName="heading")
        layout.addWidget(title)
        description = QLabel(self.profile.description)
        description.setWordWrap(True)
        layout.addWidget(description)
        info = self.info = _PlaceLabel()
        self.show_amount()
        layout.addWidget(info)
        if self.profile.terms_url:
            terms = QLabel(f'<a href="{self.profile.terms_url}">配布元の利用条件を開く</a>')
            terms.setOpenExternalLinks(True)
            layout.addWidget(terms)
        if self.profile.encoder_source_url:
            encoder = QLabel(f'<a href="{self.profile.encoder_source_url}">同梱テキストエンコーダーの配布元</a>')
            encoder.setOpenExternalLinks(True)
            layout.addWidget(encoder)
        self.consent = QCheckBox(self.profile.consent_text)
        self.consent.toggled.connect(self.refresh_buttons)
        layout.addWidget(self.consent)
        self.progress = QProgressBar()
        self.progress.setRange(0, 0)
        self.progress.hide()
        layout.addWidget(self.progress)
        self.message = _StatusLabel(self.initial_message())
        self.message.setObjectName("")
        layout.addWidget(self.message)
        layout.addStretch(1)
        buttons = QHBoxLayout()
        self.verify = QPushButton("取得済みを確認")
        self.verify.clicked.connect(lambda: self.start(False))
        self.download = QPushButton("ダウンロード", objectName="export")
        self.download.clicked.connect(lambda: self.start(True))
        self.select = QPushButton("このモデルを使う")
        self.select.setVisible((self.profile.verified_selection is not None))
        self.select.clicked.connect(lambda: self.start(False, selecting=True))
        # 取得が止まったときだけ見せる。初めから並べると、どれを押せばよいかを迷わせる
        self.local_button = QPushButton(store.LOCAL)
        self.local_button.clicked.connect(self.choose_local)
        self.local_button.hide()
        self.own_button = QPushButton("持っているモデルを使う…")
        self.own_button.setToolTip("ほかのアプリで使っているモデルや、自分でダウンロードしたファイルを、取得し直さずに使います。")
        self.own_button.clicked.connect(self.open_own)
        self.close_button = QPushButton("閉じる")
        self.close_button.clicked.connect(self.reject)
        for button in (self.verify, self.download, self.own_button, self.select, self.local_button, self.close_button):
            buttons.addWidget(button)
        layout.addLayout(buttons)
        self.refresh_buttons()

    def amount(self):
        """取得する量。途中まで取得してあるときは、全部ではなく、残りの量を先に出す。"""
        whole = store.format_size(self.profile.total_bytes)
        left = remaining(self.profile, self.cache)
        if not left or left == sum(item.size for item in self.profile.files):
            return f"最大{whole}"  # そろっているときは、下の文が取得済みと伝える
        why = "残りはこの PC にある物を使います" if own_models.usable(self.profile.files) else "途中まで取得済み"
        return f"これから取得する量: {store.partial_size_text(left)}（全部で{whole}、{why}）"

    def show_amount(self):
        self.info.setText(f"公式ファイル{self.profile.file_count}点・{self.amount()}\n"
                          f"保存先: {self.profile.snapshot_root(self.cache) if self.cache else '共有フォルダーが未設定'}")

    def already_present(self):
        """全ファイルがそろっているか（容量だけを見る。中身の照合はしない）。"""
        if not self.cache or not self.profile.files:
            return False
        try:
            root = self.profile.snapshot_root(self.cache)
        except store.ModelStoreError:
            return False
        return store.files_present(root, self.profile.files)

    def broken(self):
        """公式の物と合わないと、開いたときに分かるファイル。"""
        if not self.cache or not self.profile.files:
            return ()
        try:
            return store.broken_files(self.profile.snapshot_root(self.cache), self.profile.files)
        except store.ModelStoreError:
            return ()

    def model_status(self):
        try:
            return self.profile.forms.readiness(self.profile.snapshot_root(self.cache)) if self.cache and self.profile.forms else ""
        except (OSError, store.ModelStoreError):
            return ""

    def initial_message(self):
        status = self.model_status()
        if status == "verified":
            return "公式モデル全体のファイルは照合済みです。実際の動画生成・GPUの動作確認はまだです。"
        if status == "own":
            return "手元で選んだモデルを使います。公式ファイルの照合と手元の重みの確認は別です。実GPU動作は未確認です。"
        broken = self.broken()
        if broken:
            # 「取得し直してください」と案内されて開いた人に、取得しなくてよいと言わない。上書きはしないので、移す物を全部出す
            return (("確認が必要です。" if self.profile.forms else "") + f"公式の物と合わないファイルが {len(broken)} 点あります: {'、'.join(broken)}。\n"
                    "このファイルを保存先のフォルダーの外へ移してから「ダウンロード」を押すと、その分を取得し直します。")
        if status == "check":
            return "取得済み（確認が必要）です。公式ファイルの中身を「取得済みを確認」または「このモデルを使う」で照合できます。"
        if self.already_present():
            return (f"取得済みです（公式ファイル{self.profile.file_count}点がそろっています）。"
                    "大きなファイルの中身が正しいかは「取得済みを確認」で照合できます。")
        partials = self.partials()
        if partials:
            # 取りかけは完成品の一覧に出ないので、あることと、続きから取れることをここで伝える
            size = store.partial_size_text(sum(size for _, size in partials))
            return (f"取りかけのファイルが {len(partials)} 点（{size}）残っています。"
                    "「ダウンロード」で続きから取得します。取得はボタンを押したときだけ始まります。")
        return "取得はボタンを押したときだけ始まります。"

    def partials(self):
        return _partials(self.profile, self.cache)

    def refresh_buttons(self):
        available = self.cache is not None and self.worker is None
        self.verify.setEnabled(available)
        self.own_button.setEnabled(available)
        self.consent.setEnabled(available)
        self.download.setEnabled(available and self.consent.isChecked())
        self.select.setEnabled(available and (self.profile.verified_selection is not None))

    def choose_local(self):
        if folder := choose_local_folder(self):
            self.start(True, source=folder)

    def open_own(self):
        from .own_models_view import OwnModelsView
        OwnModelsView(self, self.profile, self.cache).exec()
        if self.profile.forms:
            self.keep_profile(renewed(self.profile, self.cache))
        self.show_amount()
        self.message.setText(self.initial_message())
        self.grow_to_message()

    def start(self, download, *, selecting=False, source=None):
        if self.worker is not None or not self.cache or (download and not self.consent.isChecked()):
            return
        if selecting and (download or not (self.profile.verified_selection is not None)):
            return
        self._selecting = selecting
        self.local_button.hide()
        self.state = (None, "")
        self._notes = {}
        self._moved = ""
        self._progress_lines = None
        job = self.worker = Transfer(self.cache, download, self, self.profile, selecting, source=source)
        job.progress.connect(self.show_progress)
        job.checking.connect(self.show_check)
        job.note.connect(self.keep_note)
        job.place.connect(self.keep_place)
        job.picked.connect(self.keep_profile)
        job.result.connect(self.capture_result)
        job.finished.connect(self.finished_job)
        self.close_button.setText("中止")
        self.message.setText("照合しています…")
        self.progress.setRange(0, 0)
        self.progress.show()
        self.refresh_buttons()
        self.grow_to_message()
        job.start()

    def keep_note(self, path, text):
        """そのファイルの進み具合の下に、取得が終わるまで出しておく文。"""
        self._notes[path] = text

    def keep_profile(self, profile):
        """別の版の一式を使うことになった。大きさと点数の行も、そちらに合わせる。"""
        self.profile = profile
        self.show_amount()

    def keep_place(self, text):
        """別の場所に取得することの知らせ。保存先の行も、すぐにその場所へ替える。"""
        self._moved = text
        self.show_amount()

    def show_progress(self, path, done, size):
        note = self._notes.get(path)
        # 画面に出すのは名前だけにする。場所は、同じ名前のファイルの知らせを取り違えないために使う
        name = path.rsplit("/", 1)[-1]
        text = f"取得中: {name}\n{done:,} / {size:,} バイト" + "".join(f"\n{line}" for line in (note, self._moved) if line)
        # 窓の高さの計算は、文の差し替えよりずっと重く、大きいモデルでは何万回も呼ばれる。
        # 行が増えるのは、ファイルか知らせが替わったときだけなので、数字だけが変わる回は文だけを替える
        if self._progress_lines == (path, note):
            self.message.setText(text)
        else:
            self._progress_lines = (path, note)
            self.say(text)
        self.progress.setRange(0, 100)
        self.progress.setValue(min(100, done * 100 // size))

    def show_check(self, path, done, size):
        name = path.rsplit("/", 1)[-1]
        text = f"ファイルが正しいかを確かめています: {name}\n{done * 100 // size}%"
        if self._progress_lines == ("check", path):
            self.message.setText(text)
        else:
            self._progress_lines = ("check", path)
            self.say(text)
        self.progress.setRange(0, 100)
        self.progress.setValue(min(100, done * 100 // size))

    def capture_result(self, files, error):
        self.state = files, error

    def finished_job(self):
        job, self.worker = self.worker, None
        job.deleteLater()
        files, error = self.state
        selecting, self._selecting = self._selecting and not job.cancel.is_set(), False
        self.progress.hide()
        self.show_amount()  # 途中で止まった窓で、続きを押す前に、残りの量が分かるように
        self.close_button.setText("閉じる")
        self.close_button.setEnabled(True)
        self.refresh_buttons()
        if not job.cancel.is_set():  # 自分で中止した人は、画面を見ている
            call_attention(self)
        if job.cancelled or self.profile.forms and job.cancel.is_set():
            if self.profile.forms:
                status = self.model_status()
                self.say("操作を中止しました。" + ("照合済みの公式ファイルは残っています。実GPU動作は未確認です。" if status == "verified" else "残ったファイルは確認が必要です。「取得済みを確認」で照合できます。"))
                return
            if job.selecting:
                self.say("選択を中止しました。")
            elif job.download:
                # 取りかけが 1 バイトも無いときに、残る・続きから取ると言わない
                if self.partials():
                    self.say("取得を中止しました。照合済みのファイルも取りかけの分も残ります。"
                             "もう一度「ダウンロード」を押すと、続きから取得します。")
                else:
                    self.say("取得を中止しました。照合済みのファイルは残ります。"
                             "もう一度「ダウンロード」を押すと、残りを取得します。")
            else:
                self.say("確認を中止しました。")
            return
        if error:
            if job.selecting:
                # 未取得のまま「このモデルを使う」を押したとき、行き止まりにしない
                error += ("\n先に同意の欄にチェックを入れて「ダウンロード」で取得してください。"
                          "取得の途中なら「取得済みを確認」で足りないファイルを確かめられます。")
            self.local_button.setVisible(job.download)
            self.say(error)
            return
        if job.selecting:
            if selecting and self.profile.forms and not self.profile.forms.ready(files):
                self.say("モデルの確認が必要です。選択する前にもう一度照合してください。")
                return
            if selecting:
                self.selected_folder = files
                self.accept()
            else:
                self.say("選択を中止しました。")
            return
        good, expected = files, self.profile.file_count
        if good == expected:
            if self.profile.forms:
                status = self.model_status()
                if status not in ("verified", "own"):
                    self.say("モデルの確認が必要です。公式ファイル全体をもう一度照合してください。")
                    return
            follow = "「このモデルを使う」を押すと、チャットでこのモデルを選びます。" if self.profile.verified_selection else ""
            moved = f"\n{self._moved}" if self._moved else ""
            self.say(f"{expected}点を照合済みです。{follow}{self.profile.ready_note}{moved}")
        else:
            self.say(f"{good} / {expected} 点を照合済み。未取得または照合できないファイルがあります。")

    def say(self, text):
        """文を入れ、窓の高さを合わせる。"""
        self.message.setText(text)
        self.grow_to_message()
        reveal(self, self.message)

    def showEvent(self, event):
        super().showEvent(event)
        # 取りかけの案内と長い保存先で行が増えるので、開いた直後の高さも合わせる
        self.grow_to_message()

    def grow_to_message(self):
        """文と保存先の行が窓に収まらないときは、切らずに、窓を縦に広げる（進み具合に添える知らせ、失敗の文、取りかけの案内）。"""
        needed = self.layout().totalHeightForWidth(self.width())
        if needed > self.height():
            self.resize(self.width(), needed)

    def reject(self):
        if self.worker is None:
            super().reject()
        else:
            self.worker.cancel.set()
            # 止まったあとの文（finished_job）と同じ言い方にする。照合と選択では、取りかけは関係しない
            kept = ""
            if self.worker.download:
                kept = "照合済みのファイルも取りかけの分も残ります。" if self.partials() else "照合済みのファイルは残ります。"
            self.say(f"中止を受け付けました。{kept}")
            self.close_button.setEnabled(False)
