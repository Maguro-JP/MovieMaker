"""実ファイルから映像を読めるか、保存確定の前に確認する。"""
import re
import subprocess
from pathlib import Path

from .pipeline import find_ffmpeg


def require_decodable_video(path):
    """ヘッダーだけでなく最低1枚をデコードする。全画質の検査ではない。"""
    try:
        result = subprocess.run(
            [find_ffmpeg(), "-nostdin", "-v", "error", "-i", str(path),
             "-map", "0:v:0", "-an", "-vf", "scale=48:32", "-frames:v", "1",
             "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"],
            capture_output=True, timeout=15,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise ValueError("作成した動画を確認できませんでした。") from exc
    if result.returncode != 0 or len(result.stdout) != 48 * 32 * 3:
        raise ValueError("作成した動画を再生できないため保存しませんでした。")


def first_frame_png(path):
    """サムネイル用に最初の 1 枚を PNG で返す。読めないときは空を返す。"""
    try:
        result = subprocess.run(
            [find_ffmpeg(), "-nostdin", "-v", "error", "-i", str(path),
             "-map", "0:v:0", "-an", "-frames:v", "1",
             "-f", "image2pipe", "-c:v", "png", "pipe:1"],
            capture_output=True, timeout=15,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except (OSError, RuntimeError, subprocess.TimeoutExpired):
        return b""
    return result.stdout if result.returncode == 0 else b""


def source_codec(path):
    """差し替え素材の映像コーデック名を返す。映像を読めないファイルは日本語で断る。

    ffprobe は同梱していないため、ffmpeg で 1 枚デコードし、入力の情報も同時に読む。
    0:V は、音楽ファイルのジャケット画像を除いた映像を指す。
    """
    name = Path(path).name
    try:
        result = subprocess.run(
            [find_ffmpeg(), "-nostdin", "-hide_banner", "-i", str(path),
             "-map", "0:V:0", "-vf", "scale=48:32", "-frames:v", "1",
             "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"],
            capture_output=True, timeout=15,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise ValueError(f"{name} を確認できませんでした。別の動画を選んでください。") from exc
    if result.returncode != 0 or len(result.stdout) != 48 * 32 * 3:
        raise ValueError(f"{name} から映像を読み込めません。映像の入った動画を選んでください。")
    for line in result.stderr.decode(errors="replace").splitlines():
        found = re.match(r"\s*Stream #0:.*?: Video: (\w+)", line)
        if found and "(attached pic)" not in line:
            return found.group(1)
    return ""


def clipping_warning(path):
    """Warn about a sharp increase in clipped channels, never reject a creative decision."""
    try:
        result = subprocess.run(
            [find_ffmpeg(), "-nostdin", "-v", "error", "-i", str(path),
             "-an", "-vf", "fps=8,scale=192:192", "-frames:v", "32",
             "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"],
            capture_output=True, timeout=20,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except (OSError, subprocess.TimeoutExpired):
        return ""
    size = 192*192*3
    if result.returncode or len(result.stdout) < size*6:
        return ""
    table = bytes(int(x < 5 or x > 250) for x in range(256))
    flags = result.stdout.translate(table)
    rates = [flags[j:j+size].count(1)/size for j in range(0,len(flags)-size+1,size)]
    n = max(2,len(rates)//4)
    first = sum(rates[:n])/n
    last = sum(rates[-n:])/n
    if last > first + .04 and last > first*1.6:
        return "後半で白飛び・黒つぶれが増えています。元動画と比較し、必要なら元に戻して再生成してください。"
    return ""


# このアプリの 1.5.22 までの版が動画を書き出したときの、x264 の設定（subme、crf）。subme は、medium が 7、veryfast が 2。
# medium の 23（画質「容量優先」の AI の動画）は、設定を選ばずに作った動画と同じなので、ここには入れず、_saved_small で見分ける。
_EARLIER_SETTINGS = {("7","14.0"),("7","18.0"),("2","16.0"),("2","17.0"),("2","18.0"),("2","23.0"),("2","24.0")}
_COLOR_NAME = re.compile(r"(?:bt|smpte|fcc|gbr|ycgco|chroma-|ictcp|ipt-)[\w-]*")


def _index_first(path):
    """MP4 の目次（moov）が、映像の中身（mdat）より前にあるか。"""
    with open(path,"rb") as file:
        for _ in range(8):
            head = file.read(16)
            size,name = int.from_bytes(head[:4],"big"),head[4:8]
            if name in (b"moov",b"mdat") or size < 8:
                return name == b"moov"
            file.seek(size-len(head),1)
    return False


def _saved_small(path, description):
    """前の版の AI の動画と同じ形か。音が無く、長さが整数の秒で、目次が先頭にある。

    ffmpeg を設定を選ばずに使うと、目次は最後になる。3 つとも揃うほかのソフトの動画は、今までどおり BT.601 として読む。
    """
    return (len(re.findall(r"^\s*Stream #",description,re.M)) == 1 and bool(re.search(r"Duration: [\d:]+\.00,",description))
            and _index_first(path))


def _from_earlier_version(path, description):
    """1.5.22 までの版が書き出した動画か。x264 が最初のコマに書き残す設定で見分ける。description は、FFmpeg が出す素材の説明。"""
    result = subprocess.run([find_ffmpeg(), "-nostdin", "-v", "error", "-i", str(path), "-map", "0:v:0", "-c", "copy",
                             "-frames:v", "1", "-f", "data", "pipe:1"], capture_output=True, timeout=15,
                            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    found = re.search(rb"x264 - core [^\0]*? - options: ([^\0]*)", result.stdout)
    if not found:
        return False
    options = dict(item.split("=",1) for item in found[1].decode("ascii","replace").split() if "=" in item)
    return (options.get("deblock") == "1:2:2" or (options.get("rc"),options.get("qp"),options.get("keyint")) == ("cqp","1","1")
            or options.get("deblock") == "1:0:0" and ((options.get("subme"),options.get("crf")) in _EARLIER_SETTINGS
                or (options.get("subme"),options.get("crf")) == ("7","23.0") and _saved_small(path,description)))


def source_color(path):
    """色空間の情報が無い HD の動画を BT.709 として読むための、映像のフィルター。要らない素材は空の文。

    FFmpeg は、情報の無い動画を寸法にかかわらず BT.601 として読む。ほかのソフトが作る HD の動画は BT.709 なので、色が変わる。
    1.5.22 までのこのアプリは HD も BT.601 で書き出していたので、その動画は、今までどおり BT.601 として読む。
    """
    try:
        result = subprocess.run([find_ffmpeg(), "-nostdin", "-hide_banner", "-i", str(path)], capture_output=True, timeout=15,
                                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        # 題名や説明にも「Video:」と書けるので、映像の流れを表す行だけを読む。
        description = result.stderr.decode(errors="replace")
        line = re.search(r"^\s*Stream #\d+:\d+[^\n]*?: Video: [^\n]*?, (?:yuv|nv|p0|p2)\w*(?:\(([^)\n]*)\))?, (\d+)x(\d+)",
                         description, re.M)
        if not line:
            return ""
        details,width,height = line[1] or "",int(line[2]),int(line[3])
        # 行列・原色・伝達特性が違うときは「行列/原色/伝達特性」と書かれ、無い項目は unknown になる。
        triple = re.search(r"([\w-]+)/([\w-]+)/[\w-]+", details)
        known = triple[1] not in ("unknown","reserved") or triple[2].startswith("bt2020") if triple else _COLOR_NAME.search(details)
        if known or max(width,height) < 1280 and min(width,height) <= 576 or _from_earlier_version(path,description):
            return ""
        return "setparams=colorspace=bt709"
    except subprocess.TimeoutExpired:
        return ""  # 遅い保存先。色が少し変わるだけなので、書き出しは続ける
