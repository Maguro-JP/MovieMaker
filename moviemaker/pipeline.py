"""指示 → サムネイル（または元絵）→ キーフレーム → 補完 → 動画。

AtelIer が「指示 → 工程を見せながら絵」なのに対して、MovieMaker は
その先「指示 → 工程を見せながら動画」。各工程は stages に記録され、
画面や CLI から「いま何が決まったか」が見える。
"""
from __future__ import annotations

import errno
import glob
import importlib.util
import math
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import dataclass, field

from . import colorgrade, flicker, inbetween
from .atomic_output import discard, temporary_beside
from .disposal import own_work
from .frames import Frame, pad_original
from .pngcodec import read_png
from .presets import DEFAULT_PRESET, resolve_preset
from .provider import (KeyframeProvider, ProceduralProvider,
                       source_camera_frame, source_camera_frames)


@dataclass
class Stage:
    name: str
    detail: str


@dataclass
class Result:
    video_path: str
    width: int
    height: int
    fps: int
    total_frames: int
    keyframes: list[Frame]
    thumbnail: Frame
    stages: list[Stage] = field(default_factory=list)
    segmented: bool = False


# 際限のない大きさ・長さでメモリと時間を食い潰さないための上限。
MAX_WIDTH = 4096
MAX_HEIGHT = 4096
MAX_SECONDS = 3600.0
MAX_FPS = 240
# ffmpeg がぶら下がっても全体が止まり続けないための制限（秒）。
ENCODE_TIMEOUT = 600
# 書き出しの品質（libx264 の CRF。小さいほど高画質・大容量）。
# CRF が画質の主レバー（第6班の実測: 23→18 で PSNR +2.7〜+4.2dB）。
# 値は presets.py を唯一の出どころとし、既定プリセット（standard）の
# CRF をそのまま使う。ここに別途数値を書くとプリセットと食い違う
# ため、定数はプリセットから引く。
DEFAULT_CRF = resolve_preset(DEFAULT_PRESET)["crf"]
# x264 のループ内デブロックの強さ（alpha:beta = 2:2）。第24班の
# 実測で、CRF18 同士・容量ほぼ同じのままブロック量が 0.112 →
# 0.035（−69%）、輪郭のザラつきも −54% になった設定。同班の実測で
# 却下された nr（ブロック悪化）と hqdn3d 前段（ディゾルブ区間の
# 平坦部を壊す）は入れない。
# x264-params は ":" 区切りのため、deblock の "a:b" は "\:" で
# 逃がして渡す（逃がさないと ffmpeg が区切りと解釈して失敗する。
# 第24班の計測スクリプトと同じ渡し方で、x264 の設定表示が
# deblock=1:2:2 になることを確認済み）。
X264_DEBLOCK = "2:2"
X264_PARAMS = "deblock=2\\:2"
# 分割生成へ切り替える目安。全フレームをメモリに抱えたときの推定
# バイト数（総フレーム数 × 幅 × 高さ × 3）がこれを超えたら、区間ごとに
# 生成して 1 本のエンコードの流れへ流す。5 分・640x360・24fps は
# 約 5GB になるので、従来経路では抱えきれない。
SPLIT_THRESHOLD_BYTES = 256 * 1024 * 1024



MIN_SIDE = 16


def too_small_message(width: int, height: int) -> str:
    """動画にできない小ささのとき、今の大きさと最小値を添えて伝える。"""
    return (f"大きさが小さすぎます（いまは 幅 {width} × 高さ {height}）。"
            f"幅も高さも {MIN_SIDE} ピクセル以上の大きさで作り直してください。")

# アプリが書き出す MP4 は、どの経路でも BT.709（範囲は tv）にそろえる。経路ごとに行列が違うと、
# 動画編集でつないだ境目で色が変わる。色空間の情報が無い素材は、FFmpeg が BT.601 として読んで変換する
# （ほかのソフトで作った HD の動画だけは、media_check.source_color が BT.709 と伝える）。
# 新しい FFmpeg は符号化の色の情報をフィルターの出力のコマから取るため、原色と伝達特性は setparams で付ける。
# accurate_rnd と full_chroma_int は、YUV どうしの変換で灰色や白がずれないようにする。
BT709_FILTER = ("scale=out_color_matrix=bt709:out_range=tv:flags=accurate_rnd+full_chroma_int,"
                "format=yuv420p,setparams=color_primaries=bt709:color_trc=bt709")
BT709_TAGS = ("-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv")


# 配布版は黒い窓を持たないので、付けないと、書き出しのたびに ffmpeg の黒い窓が出る。閉じられると、作成ごと止まる。
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
# 場所を決めずに ffmpeg を指す印（ai_movie.run_process に渡す）。
FFMPEG = "ffmpeg"
# 断られた起動をやり直すまでの秒。セキュリティーソフトの検査が終われば、すぐに動くことがある。
_RETRY_WAITS = (0.2, 0.6)
# 続けて断られている間は、画面のスレッドでは待たずに試す。履歴の絵などで何度も呼ぶので、毎回待つと画面が止まる。
# 裏の書き出しは、ほかの所が断られた直後でも、いつもどおり待ってやり直す。
_NO_WAIT_FOR = 30
_refused_at = None


class FfmpegRefused(RuntimeError):
    """ffmpeg はあるのに、起動を断られた。

    OSError にしないのは、受け取る側が、素材や保存先を開けなかった失敗と取り違えて、違う直し方を案内するため。
    """


def _packaged_ffmpeg() -> str | None:
    """imageio-ffmpeg に入っている ffmpeg。環境変数も PATH も見ず、起動もしない。"""
    folders = []
    if getattr(sys, "_MEIPASS", None):
        folders.append(os.path.join(sys._MEIPASS, "imageio_ffmpeg"))
    try:
        spec = importlib.util.find_spec("imageio_ffmpeg")
    except ValueError:
        spec = None
    if spec is not None:
        folders += spec.submodule_search_locations or []
    for folder in folders:
        for path in sorted(glob.glob(os.path.join(glob.escape(folder), "binaries", "ffmpeg*"))):
            if os.path.isfile(path):
                return path
    return None


def _ffmpeg_places():
    """使える見込みのある ffmpeg を、先に試す順に 1 つずつ返す。"""
    seen = set()

    def fresh(path):
        if not path or path in seen or not os.path.isfile(path):
            return False
        seen.add(path)
        return True
    packaged = _packaged_ffmpeg()
    if fresh(packaged):
        yield packaged
    try:
        import imageio_ffmpeg
        other = imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        other = None
    if fresh(other):
        yield other
    system = shutil.which("ffmpeg")
    if system is not None and system not in seen:
        yield system


def find_ffmpeg() -> str:
    """書き出しに使う ffmpeg の場所を決める。

    同梱の物を直接指す。環境変数 IMAGEIO_FFMPEG_EXE と PATH は、ほかのソフトが書き換えることがあり、
    無い場所や古い ffmpeg を指していても気付けないので、同梱の物が無いときだけ使う。
    どれも無ければ、何が足りないかを書いた RuntimeError を出す。
    """
    for path in _ffmpeg_places():
        return path
    raise RuntimeError(
        "ffmpeg が見つかりません。動画の書き出しには ffmpeg が必要です。"
        "同梱版（imageio-ffmpeg）もシステムの ffmpeg も無いため書き出せません")


def _refusal(exc: OSError) -> str:
    """起動の失敗の種類。"wait" は待てば動くかもしれない、"next" は別の ffmpeg を試す、"" は ffmpeg のせいではない。"""
    # 5 は拒否、32 は使用中、225 と 226 はウイルスの検出、1260 と 4551 は会社や Windows の実行の制限、193 と 216 は壊れたか別の種類の CPU のファイル
    code = getattr(exc, "winerror", None)
    if isinstance(exc, PermissionError) or exc.errno == getattr(errno, "ETXTBSY", -1) or code in (5, 32, 225):
        return "wait"
    if isinstance(exc, FileNotFoundError) or exc.errno == errno.ENOEXEC or code in (193, 216, 226, 1260, 4551):
        return "next"
    return ""


def _launch(start, args, how):
    global _refused_at
    how.setdefault("creationflags", NO_WINDOW)
    refused_lately = _refused_at is not None and time.monotonic() - _refused_at < _NO_WAIT_FOR
    waits = () if refused_lately and threading.current_thread() is threading.main_thread() else _RETRY_WAITS
    first = find_ffmpeg()
    told = []

    def places():
        yield first
        yield from (path for path in _ffmpeg_places() if path != first)
    for place in places():
        for wait in (*waits, None):
            try:
                done = start([place, *args], **how)
            except OSError as exc:
                kind = _refusal(exc)
                if not kind:
                    raise
                refused = exc
                if kind == "next" or wait is None:
                    told.append(f"{place}: {exc}")
                    break
                time.sleep(wait)
            else:
                _refused_at = None
                return done
    _refused_at = time.monotonic()
    from . import debuglog
    debuglog.write("ffmpeg を起動できませんでした", "\n".join(told))
    raise FfmpegRefused("動画を読み書きする部品（ffmpeg）の起動を、この PC に断られました。"
                        "セキュリティーソフトの隔離や制限の一覧を確かめ、次のファイルを許可してから、もう一度試してください。\n"
                        + first) from refused


def ffmpeg_run(args: list[str], **how) -> subprocess.CompletedProcess:
    """ffmpeg を起動し、終わるまで待つ。args には ffmpeg の場所を含めない。how は subprocess.run に渡す。

    ffmpeg の起動は、この関数か ffmpeg_start だけで行う（test_ffmpeg_launch.py が確かめる）。
    """
    return _launch(subprocess.run, args, how)


def ffmpeg_start(args: list[str], **how) -> subprocess.Popen:
    """ffmpeg を起動し、待たずにプロセスを返す。how は subprocess.Popen に渡す。"""
    return _launch(subprocess.Popen, args, how)


def _run_ffmpeg(cmd: list[str]) -> None:
    try:
        proc = ffmpeg_run(cmd, capture_output=True, text=True,
                          errors="replace", timeout=ENCODE_TIMEOUT)
    except subprocess.TimeoutExpired:
        raise RuntimeError(f"ffmpeg が {ENCODE_TIMEOUT} 秒以内に終わりませんでした")
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg が失敗しました: {proc.stderr[-400:]}")


def _sibling_tmp(out_path: str) -> str:
    """出力先と同じフォルダに、書きかけ用の一時ファイルを作る。

    ffmpeg を出力先へ直接書かせると、失敗やタイムアウトのときに
    既存の動画が書きかけで上書きされる。一時ファイルへ書き、完成
    したときだけ os.replace で差し替える（同じフォルダなので、
    差し替えは途中の状態を見せない）。使い終えたら discard に渡す。
    """
    return temporary_beside(out_path, ".mp4")


def _encode(frames: list[Frame], fps: int, out_path: str, workdir: str,
            crf: int = DEFAULT_CRF) -> None:
    """フレーム列を mp4 に書き出す。

    以前は全フレームを PNG にしてから ffmpeg に読ませていたが、PNG の
    圧縮・展開とディスク往復が律速だった。RGB バイト列を rawvideo で
    パイプに流すと、ffmpeg が受け取る画素は PNG 経由と同一になり、
    出来上がる mp4 はバイト単位で一致する（実測で SHA-256 の一致を
    確認。320x240・96枚で書き出し 1.51s → 0.32s、640x360・96枚で
    2.19s → 0.87s）。
    """
    if not frames:
        raise RuntimeError("書き出すフレームがありません")
    width, height = frames[0].width, frames[0].height
    tmp = _sibling_tmp(out_path)
    cmd = ["-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
           "-s", f"{width}x{height}", "-framerate", str(fps), "-i", "-",
           "-vf", BT709_FILTER,
           "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", str(crf),
           "-x264-params", X264_PARAMS, *BT709_TAGS,
           "-movflags", "+faststart", tmp]
    raw = b"".join(bytes(fr.data) for fr in frames)
    try:
        try:
            proc = ffmpeg_run(cmd, input=raw, capture_output=True,
                              timeout=ENCODE_TIMEOUT)
        except subprocess.TimeoutExpired:
            raise RuntimeError(f"ffmpeg が {ENCODE_TIMEOUT} 秒以内に終わりませんでした")
        if proc.returncode != 0:
            tail = proc.stderr.decode("utf-8", errors="replace")[-400:]
            raise RuntimeError(f"ffmpeg が失敗しました: {tail}")
        os.replace(tmp, out_path)
    finally:
        # 成功時は差し替え済みで残っていない。失敗時は書きかけを消す。
        discard(tmp)


class _FrameSink:
    """1 本の ffmpeg プロセスへフレームを流し続ける受け口。

    分割生成でもエンコードは 1 本の流れで通すためのもの。部分ファイル
    ごとに独立にエンコードして連結する方式だと、各部分の先頭が
    キーフレームになり、部分の末尾は予測の連鎖で少しずつずれていく
    ため、継ぎ目で画が一段跳ぶ（実測: 継ぎ目のフレーム間差分が
    一括エンコードの約3倍。runs/quality-tuning/boundaries 参照）。
    生成は区間ごとでも、エンコードを通しにすれば継ぎ目自体が
    無くなる。抱えるフレームは書き出し済みで捨てられるので、
    メモリは従来の分割生成と同じく区間の長さに比例する。
    """

    def __init__(self, out_path: str, width: int, height: int, fps: int,
                 crf: int = DEFAULT_CRF):
        self.width = width
        self.height = height
        self._out_path = out_path
        self._tmp = _sibling_tmp(out_path)
        cmd = ["-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
               "-s", f"{width}x{height}", "-framerate", str(fps), "-i", "-",
               "-vf", BT709_FILTER,
               "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", str(crf),
               "-x264-params", X264_PARAMS, *BT709_TAGS,
               "-movflags", "+faststart", self._tmp]
        try:
            self._proc = ffmpeg_start(cmd, stdin=subprocess.PIPE,
                                      stdout=subprocess.DEVNULL,
                                      stderr=subprocess.PIPE)
        except BaseException:
            discard(self._tmp)
            raise

    def write(self, frames: list[Frame]) -> None:
        for fr in frames:
            if fr.width != self.width or fr.height != self.height:
                raise ValueError("フレームの大きさがそろっていません")
            self._proc.stdin.write(bytes(fr.data))

    def close(self) -> None:
        """書き終えて、完成したときだけ出力先へ差し替える。"""
        try:
            try:
                _, errors = self._proc.communicate(timeout=ENCODE_TIMEOUT)
            except subprocess.TimeoutExpired:
                self._proc.kill()
                self._proc.communicate()
                raise RuntimeError(f"ffmpeg が {ENCODE_TIMEOUT} 秒以内に終わりませんでした")
            if self._proc.returncode != 0:
                tail = errors.decode("utf-8", errors="replace")[-400:]
                raise RuntimeError(f"ffmpeg が失敗しました: {tail}")
            os.replace(self._tmp, self._out_path)
        finally:
            discard(self._tmp)

    def abort(self) -> None:
        """途中で失敗したとき、書きかけを捨てて出力先に手を付けない。"""
        try:
            self._proc.kill()
            self._proc.wait()
            for pipe in (self._proc.stdin, self._proc.stderr):
                try:
                    pipe.close()
                except OSError:
                    pass
        finally:
            discard(self._tmp)


def _open_sink(out_path: str, width: int, height: int, fps: int,
               crf: int = DEFAULT_CRF) -> _FrameSink:
    return _FrameSink(out_path, width, height, fps, crf=crf)


def _concat_parts(part_paths: list[str], out_path: str, workdir: str) -> None:
    """分割生成の部分ファイルを、再エンコードせずに 1 本へ連結する。"""
    list_path = os.path.join(workdir, "concat.txt")
    with open(list_path, "w", encoding="utf-8") as f:
        for p in part_paths:
            f.write(f"file '{os.path.abspath(p)}'\n")
    cmd = ["-y", "-f", "concat", "-safe", "0", "-i", list_path,
           "-c", "copy", "-movflags", "+faststart", out_path]
    _run_ffmpeg(cmd)


def _auto_kwargs(motion_radius: int | None) -> dict:
    """fill_segment 系へ渡す探索半径の指定を組み立てる。

    None（既定）は引数自体を渡さず、従来どおりの推定になる。
    12 は第3班の実測で、実の動きのある区間で中間フレームの誤差が
    12〜15% 減る代わりに推定が約 2 倍の時間になる選択肢。
    """
    if motion_radius is None:
        return {}
    if motion_radius <= 0:
        raise ValueError("探索半径は正の数で指定してください")
    return {"search_radius": motion_radius}


def _fill_detail(made_between: int, dissolved: int,
                 flicker_fix: bool = False) -> str:
    """補完ステージの説明。ディゾルブへ切り替えた区間があれば明記する。"""
    detail = f"キーフレームの間に {made_between} 枚を補完しました"
    if dissolved:
        detail += (f"（{dissolved} 区間は動き推定の信頼度が低いため"
                   "ディゾルブに切り替えました）")
    if flicker_fix:
        detail += ("（ちらつき補正として、フレーム平均のゲイン補正を"
                   "適用しました）")
    return detail


def _smoothstep(t: float) -> float:
    """0→1 を両端で傾き 0 にしてつなぐ（境目の速度段差を消すため）。"""
    return t * t * (3.0 - 2.0 * t)


# 補完の末尾をキーフレームへ寄せる枚数と、寄せ始める最低の補完枚数。
# 補完フレームは終端のキーフレームに完全には一致しない（動きの取れない
# ブロックは片側の絵のままになる）ため、補完枚数が多い区間では、その
# 残差がキーフレームへの最後の 1 歩に集中して段差になる。末尾の
# 約1秒分を徐々にキーフレーム側へ混合すると、残差が末尾全体に
# 分散して段差が見えなくなる（実測: runs/quality-tuning/boundaries）。
TAIL_BLEND_FRAMES = 24
TAIL_BLEND_MIN_FILL = 48


def _fill_segment_auto_converged(a: Frame, b: Frame, count: int,
                                 block: int = 16,
                                 search_radius: int | None = None
                                 ) -> tuple[list[Frame], str]:
    """fill_segment_auto に、境目と色の手当てを重ねた補完列を返す。

    方式の選択（動き補完／ディゾルブ自動切替）は fill_segment_auto の
    まま。動き補完になった区間だけに、次の 2 つを掛ける。
    - 色の安定化（colorgrade.stabilize の平均・標準偏差方式）:
      補完フレームの色統計をキーフレーム間の直線へ乗せ、AI
      キーフレーム同士の色味のずれが補完の途中でうねるのを抑える
      （実測: runs/quality-tuning/color。ディゾルブ区間は現行の
      混合で既にほぼ直線に乗っているため掛けない。線形光
      ディゾルブは実測で逆効果だったので採用しない）。
    - 末尾収束: 補完が TAIL_BLEND_MIN_FILL 枚以上の区間で、末尾
      TAIL_BLEND_FRAMES 枚を終端キーフレームへ smoothstep の重みで
      徐々に混合する（上の定数の説明を参照）。
    """
    # search_radius は指定されたときだけ fill_segment_auto へ渡す
    # （未指定は inbetween 側の既定 6 のまま。常に渡すと、引数の形を
    # 固定した差し替えとぶつかる）。
    auto_args = ({} if search_radius is None
                 else {"search_radius": search_radius})
    between, mode = inbetween.fill_segment_auto(
        a, b, count, block=block, **auto_args)
    if mode != "inbetween" or not between:
        return between, mode
    between = colorgrade.stabilize(between, a, b, "mean_std")
    if len(between) < TAIL_BLEND_MIN_FILL:
        return between, mode
    k = min(len(between), TAIL_BLEND_FRAMES)
    for j in range(k):
        i = len(between) - k + j
        w = _smoothstep((j + 1) / (k + 1))
        between[i] = _dissolve(between[i], b, w)
    return between, mode


def make_animation(instruction: str, out_path: str,
                   source_path: str | None = None,
                   seconds: float = 4.0, fps: int = 24,
                   width: int = 320, height: int = 240,
                   keyframe_count: int = 3,
                   provider: KeyframeProvider | None = None,
                   block: int = 16,
                   segmented: bool | None = None,
                   crf: int = DEFAULT_CRF,
                   flicker_fix: bool = True,
                   motion_radius: int | None = None,
                   on_stage=None, *, preserve_source_size: bool = False,
                   procedural_motion: bool = False) -> Result:
    """指示から動画を作る。元絵があればその絵に合わせ、無ければサムネから。

    segmented=True なら区間ごとに生成して 1 本のエンコードの流れへ
    流す（メモリ使用量は総フレーム数ではなく区間の長さに比例する）。
    None（既定）なら、全フレームを抱えたときの推定バイト数が
    SPLIT_THRESHOLD_BYTES を超える場合に自動で分割経路を選ぶ。
    どちらの経路でも作られるフレーム列は同一。

    flicker_fix=True（既定）なら、書き出し前にちらつき補正
    （フレーム平均のゲイン補正、flicker.py）をかける。第11班の実測で
    全体・色のちらつき −50〜−64%・鮮明度の低下なしと確認された側を
    既定にした。分割経路でも補正比は全編の平均から決める（先に全区間
    の平均だけを集めてから作り直す）ので、一括経路とフレーム列は
    一致する。元絵 1 枚のカメラ経路は「絵そのものは加工しない」
    経路なので、補正の対象外。
    元絵は縮小せず、指定のキャンバスが小さい場合は実寸まで広げる。
    preserve_source_size=True は幅・高さの指定自体を使わず元絵を優先し、
    符号化に必要な余白以外は足さない。カメラ演出の処理とは独立している。
    motion_radius は動き推定の探索半径の上書き（None = 従来どおり）。
    """
    native_source = None
    extend_outer_edge = False
    auto_kw = _auto_kwargs(motion_radius)
    if not instruction or not instruction.strip():
        raise ValueError("指示が空です")
    if not math.isfinite(seconds) or not math.isfinite(fps):
        raise ValueError("秒数と fps は有限の数で指定してください")
    if seconds <= 0 or fps <= 0:
        raise ValueError("秒数と fps は正の数で指定してください")
    if seconds > MAX_SECONDS:
        raise ValueError(f"長さは {MAX_SECONDS:.0f} 秒までです")
    if fps > MAX_FPS:
        raise ValueError(f"fps は {MAX_FPS} までです")
    if source_path is not None and not os.path.isfile(source_path):
        raise ValueError(f"元絵が見つかりません: {source_path}")
    if source_path is not None:
        if not preserve_source_size and (width < 1 or height < 1):
            raise ValueError("大きさは正の数で指定してください")
        w, h, pixels = read_png(source_path)
        if preserve_source_size:
            width, height = w, h
        else:
            width, height = max(width, w), max(height, h)
            extend_outer_edge = width > w or height > h
        # yuv420p が必要とする偶数寸法と最小サイズは、ピクセルを拡大せず余白で満たす。
        width, height = max(16, width + width % 2), max(16, height + height % 2)
        native_source = Frame(w, h, pixels)
    if width < 16 or height < 16:
        raise ValueError(too_small_message(width, height))
    if width > MAX_WIDTH or height > MAX_HEIGHT:
        raise ValueError(f"大きさは {MAX_WIDTH}x{MAX_HEIGHT} までです")
    if width % 2 or height % 2:
        raise ValueError("幅と高さは偶数で指定してください（yuv420p の都合）")
    if keyframe_count < 2:
        raise ValueError("キーフレームは 2 枚以上必要です")
    provider = provider or ProceduralProvider()
    stages: list[Stage] = []

    def report(stage):
        stages.append(stage)
        if on_stage is not None:
            on_stage(stage)


    source: Frame | None = None
    if native_source is not None:
        source = pad_original(native_source, width, height, edge=extend_outer_edge)
        report(Stage("元絵", f"{source_path} を基準の絵にしました"))
    thumbnail = provider.thumbnail(instruction, width, height, source)
    if thumbnail.width != width or thumbnail.height != height:
        raise ValueError("サムネイルの大きさが指定と合いません")
    if source is None:
        if getattr(provider, "name", "") == "atelier":
            report(Stage("サムネイル", "AtelIer の一式の先頭（白紙）から、工程の順に描いていきます"))
        else:
            report(Stage("サムネイル", "指示から基準の 1 枚を作りました"))

    keys = provider.keyframes(instruction, keyframe_count, width, height, source)
    if len(keys) != keyframe_count:
        raise ValueError("キーフレームの枚数が指定と合いません")
    for fr in keys:
        if fr.width != width or fr.height != height:
            raise ValueError("キーフレームの大きさが指定と合いません")
    report(Stage("キーフレーム", f"{len(keys)} 枚が決まりました"))

    total_target = max(len(keys), int(round(seconds * fps)))
    if procedural_motion and source is None and type(provider) is ProceduralProvider:
        # 図形の位置は式で決まるので、隣り合う画像から推定せず時刻ごとに描く。
        sink = _open_sink(out_path, width, height, fps, crf=crf)
        try:
            for i in range(total_target):
                if i % 4 == 0 or i == total_target - 1:
                    report(Stage("補完", f"図形の動きを描画中  {i + 1} / {total_target}"))
                sink.write([provider.scene(instruction, width, height, i / (total_target - 1))])
        except BaseException:
            sink.abort()
            raise
        sink.close()
        report(Stage("書き出し", f"{out_path}（{total_target} フレーム / {fps}fps）"))
        return Result(out_path, width, height, fps, total_target, keys, thumbnail, stages)

    segments = len(keys) - 1
    # 全体が total_target 枚になるよう、補完の枚数を区間に配る（余りは最後）。
    fill_total = max(0, total_target - 1 - segments)
    fill_each = fill_total // segments
    fill_last = fill_total - fill_each * (segments - 1)
    fills = [fill_last if s == segments - 1 else fill_each
             for s in range(segments)]
    if segmented is None:
        segmented = total_target * width * height * 3 > SPLIT_THRESHOLD_BYTES

    if source is not None:
        # 元絵 1 枚の経路。キーフレーム（元絵の拡大違い）間を動き補完で
        # つなぐと、拡大の動きをブロックの平行移動で表せず絵が千切れる
        # （実証 source-route.mp4 の中間フレームで確認）。補完は使わず、
        # 全フレームを元絵からの切り抜き＋拡大（パン・ズーム）で作る。
        report(Stage(
            "カメラ",
            "元絵 1 枚の上をパン・ズーム（Ken Burns 式）で動かしました。"
            "絵そのものは加工しておらず、被写体は自律的には動きません"))
        workdir = own_work(tempfile.mkdtemp(prefix="moviemaker-"))
        try:
            if segmented:
                # 元絵経路も、部分ファイル＋連結では継ぎ目で画が跳ぶ
                # ため、区間ごとに作って 1 本の流れへ流す
                # （_FrameSink の説明と実測を参照）。
                step = max(1, min(96, SPLIT_THRESHOLD_BYTES // (width * height * 3)))
                chunks = 0
                sink = _open_sink(out_path, width, height, fps, crf=crf)
                try:
                    for start in range(0, total_target, step):
                        sink.write([
                            source_camera_frame(source, i, total_target)
                            for i in range(start,
                                           min(start + step, total_target))])
                        chunks += 1
                except BaseException:
                    sink.abort()
                    raise
                sink.close()
                report(Stage(
                    "書き出し",
                    f"{out_path}（{total_target} フレーム / {fps}fps"
                    f"・{chunks} 区間を分割生成して 1 本の流れで書き出し）"))
                return Result(out_path, width, height, fps, total_target,
                              keys, thumbnail, stages, segmented=True)
            frames = source_camera_frames(source, total_target)
            _encode(frames, fps, out_path, workdir, crf=crf)
        finally:
            shutil.rmtree(workdir, ignore_errors=True)
        report(Stage(
            "書き出し", f"{out_path}（{total_target} フレーム / {fps}fps）"))
        return Result(out_path, width, height, fps, total_target,
                      keys, thumbnail, stages)

    workdir = own_work(tempfile.mkdtemp(prefix="moviemaker-"))
    try:
        dissolved = 0
        if segmented:
            # 区間ごとに作って、1 本のエンコードの流れへそのまま流す。
            # 抱えるフレームは 1 区間分だけなので、長い動画でも
            # メモリは総フレーム数ではなく区間の長さに比例する。
            # 部分ファイルへ分けて連結する方式は継ぎ目で画が跳ぶため
            # 使わない（_FrameSink の説明と実測を参照）。
            total_frames = 0
            made_between = 0
            ratios = None
            if flicker_fix:
                # ちらつき補正の比は全編のフレーム平均から決める
                # （部分ごとに決めると一括経路とフレーム列がずれる）。
                # 先に全区間を作って平均だけを集め（フレーム自体は
                # 捨てる）、作り直すときに比をかける。補完の計算は
                # 2 回走るが、抱えるのは平均の列だけなので、メモリは
                # 区間の長さに比例したまま。
                all_means: list[tuple[float, float, float]] = []
                for s in range(segments):
                    between, _mode = _fill_segment_auto_converged(
                        keys[s], keys[s + 1], fills[s], block=block,
                        **auto_kw)
                    seg_frames = [keys[s], *between]
                    if s == segments - 1:
                        seg_frames.append(keys[s + 1])
                    all_means.extend(
                        flicker.channel_means(fr) for fr in seg_frames)
                ratios = flicker.gain_ratios(all_means)
            pos = 0
            sink = _open_sink(out_path, width, height, fps, crf=crf)
            try:
                for s in range(segments):
                    between, mode = _fill_segment_auto_converged(
                        keys[s], keys[s + 1], fills[s], block=block,
                        **auto_kw)
                    if mode == "dissolve":
                        dissolved += 1
                    made_between += len(between)
                    seg_frames = [keys[s], *between]
                    if s == segments - 1:
                        seg_frames.append(keys[s + 1])
                    if ratios is not None:
                        seg_frames = flicker.apply_ratios(
                            seg_frames, ratios[pos:pos + len(seg_frames)])
                        pos += len(seg_frames)
                    sink.write(seg_frames)
                    total_frames += len(seg_frames)
            except BaseException:
                sink.abort()
                raise
            sink.close()
            report(Stage(
                "補完", _fill_detail(made_between, dissolved, flicker_fix)))
            report(Stage(
                "書き出し",
                f"{out_path}（{total_frames} フレーム / {fps}fps"
                f"・{segments} 区間を分割生成して 1 本の流れで書き出し）"))
            return Result(out_path, width, height, fps, total_frames,
                          keys, thumbnail, stages, segmented=True)
        frames: list[Frame] = [keys[0]]
        made_between = 0
        for s in range(segments):
            between, mode = _fill_segment_auto_converged(
                keys[s], keys[s + 1], fills[s], block=block, **auto_kw)
            if mode == "dissolve":
                dissolved += 1
            made_between += len(between)
            frames.extend(between)
            frames.append(keys[s + 1])
        report(Stage(
            "補完", _fill_detail(made_between, dissolved, flicker_fix)))
        if flicker_fix:
            frames = flicker.correct_frames(frames)
        _encode(frames, fps, out_path, workdir, crf=crf)
    finally:
        shutil.rmtree(workdir, ignore_errors=True)
    report(Stage("書き出し", f"{out_path}（{len(frames)} フレーム / {fps}fps）"))
    return Result(out_path, width, height, fps, len(frames), keys, thumbnail, stages)


# 区間のつなぎ方。inbetween=動きを追う補完 / dissolve=混合（時刻は
# smoothstep で両端をなだらかにする） / cut=つなぎ無し。
TRANSITIONS = ("inbetween", "dissolve", "cut")


def _dissolve(a: Frame, b: Frame, t: float) -> Frame:
    """a と b を時刻 t で線形混合した 1 枚を作る（t = j/(補完枚数+1)）。"""
    out = Frame(a.width, a.height, bytes(a.width * a.height * 3))
    da, db, od = a.data, b.data, out.data
    keep = 1.0 - t
    for i in range(len(od)):
        od[i] = int(da[i] * keep + db[i] * t)
    return out


def make_from_keyframes(keyframes: list[Frame], out_path: str, *,
                        fps: int = 24,
                        segment_seconds: list[float] | None = None,
                        transitions: list[str] | None = None,
                        thumbnail: Frame | None = None,
                        label: str = "手動",
                        crf: int = DEFAULT_CRF,
                        flicker_fix: bool = True,
                        motion_radius: int | None = None) -> Result:
    """手持ちのキーフレーム列から、区間ごとの指定で動画を組み立てる。

    segment_seconds は区間ごとの長さ（秒）で、長さは
    len(keyframes)-1。省略時は各 1.0 秒。区間の補完枚数は
    max(0, round(秒×fps) - 1)。transitions は区間ごとのつなぎ方で、
    省略時は全部 "inbetween"。"cut" は補完 0 枚（秒数は無視する）。
    flicker_fix=True（既定）なら、書き出し前にちらつき補正
    （フレーム平均のゲイン補正、flicker.py）をかける。渡された
    キーフレーム自体は書き換えない（補正は組み立てた列のコピーに
    かかり、Result.keyframes は元のまま）。
    motion_radius は動き推定の探索半径の上書き（None = 従来どおり）。
    """
    auto_kw = _auto_kwargs(motion_radius)
    if not math.isfinite(fps):
        raise ValueError("fps は有限の数で指定してください")
    if fps <= 0:
        raise ValueError("fps は正の数で指定してください")
    if fps > MAX_FPS:
        raise ValueError(f"fps は {MAX_FPS} までです")
    keys = list(keyframes)
    if len(keys) < 2:
        raise ValueError("キーフレームは 2 枚以上必要です")
    width, height = keys[0].width, keys[0].height
    for index, fr in enumerate(keys, start=1):
        if fr.width != width or fr.height != height:
            # どの絵が、どれだけずれているかを言わないと直しようがない。
            raise ValueError(
                f"キーフレームの大きさがそろっていません（1 枚目は {width}×{height}、"
                f"{index} 枚目は {fr.width}×{fr.height}）。"
                "画像編集アプリで、すべての絵を同じ大きさにそろえてから、もう一度お試しください。")
    if width < 16 or height < 16:
        raise ValueError(too_small_message(width, height))
    if width > MAX_WIDTH or height > MAX_HEIGHT:
        raise ValueError(f"大きさは {MAX_WIDTH}x{MAX_HEIGHT} までです")
    if width % 2 or height % 2:
        raise ValueError("幅と高さは偶数で指定してください（yuv420p の都合）")
    if thumbnail is None:
        thumbnail = keys[0].copy()
    elif thumbnail.width != width or thumbnail.height != height:
        raise ValueError("サムネイルの大きさがキーフレームと合いません")

    segments = len(keys) - 1
    if segment_seconds is None:
        seconds_list = [1.0] * segments
    else:
        seconds_list = list(segment_seconds)
        if len(seconds_list) != segments:
            raise ValueError(
                f"区間の長さの数が合いません: キーフレーム {len(keys)} 枚には "
                f"{segments} 区間ですが、{len(seconds_list)} 個指定されました")
    if transitions is None:
        transition_list = ["inbetween"] * segments
    else:
        transition_list = list(transitions)
        if len(transition_list) != segments:
            raise ValueError(
                f"つなぎ方の数が合いません: キーフレーム {len(keys)} 枚には "
                f"{segments} 区間ですが、{len(transition_list)} 個指定されました")
    for s, (sec, how) in enumerate(zip(seconds_list, transition_list)):
        if how not in TRANSITIONS:
            raise ValueError(
                f"区間 {s + 1} のつなぎ方が分かりません: {how!r}"
                f"（使えるのは {' / '.join(TRANSITIONS)} です）")
        if not math.isfinite(sec):
            raise ValueError(f"区間 {s + 1} の長さは有限の数で指定してください")
        if sec < 0:
            raise ValueError(f"区間 {s + 1} の長さが負です: {sec}")
    # cut の区間は長さを無視するので、上限の数え方からも外す。
    total_seconds = sum(sec for sec, how in zip(seconds_list, transition_list)
                        if how != "cut")
    if total_seconds > MAX_SECONDS:
        raise ValueError(f"長さは合計 {MAX_SECONDS:.0f} 秒までです")

    stages: list[Stage] = [
        Stage("キーフレーム", f"{label}: {len(keys)} 枚のキーフレームから組み立てます")]
    frames: list[Frame] = [keys[0]]
    for s in range(segments):
        sec = float(seconds_list[s])
        how = transition_list[s]
        if how == "cut":
            fill = 0
            detail = f"{sec:g} 秒 / cut / 補完 0 枚（長さは無視します）"
            between: list[Frame] = []
        else:
            fill = max(0, round(sec * fps) - 1)
            if how == "dissolve":
                detail = f"{sec:g} 秒 / {how} / 補完 {fill} 枚"
                # 線形混合だと区間ごとに 1 歩の大きさが変わり、
                # キーフレームの所で変化の速さが段になる。時刻に
                # smoothstep を掛けると両端で速さが 0 に近づき、
                # 境目の段差が消える（実測: quality-tuning/boundaries）。
                # _dissolve 自体は線形のまま（既存テストが固定）。
                between = [_dissolve(keys[s], keys[s + 1],
                                     _smoothstep((j + 1) / (fill + 1)))
                           for j in range(fill)]
            else:
                between, mode = _fill_segment_auto_converged(
                    keys[s], keys[s + 1], fill, **auto_kw)
                how_disp = ("inbetween" if mode == "inbetween"
                            else "inbetween→dissolve（自動切替）")
                detail = f"{sec:g} 秒 / {how_disp} / 補完 {fill} 枚"
        stages.append(Stage(f"区間{s + 1}", detail))
        frames.extend(between)
        frames.append(keys[s + 1])

    if flicker_fix:
        frames = flicker.correct_frames(frames)
    workdir = own_work(tempfile.mkdtemp(prefix="moviemaker-"))
    try:
        _encode(frames, fps, out_path, workdir, crf=crf)
    finally:
        shutil.rmtree(workdir, ignore_errors=True)
    encode_detail = f"{out_path}（{len(frames)} フレーム / {fps}fps"
    if flicker_fix:
        encode_detail += "・ちらつき補正を適用"
    encode_detail += "）"
    stages.append(Stage("書き出し", encode_detail))
    return Result(out_path, width, height, fps, len(frames), keys, thumbnail, stages)
