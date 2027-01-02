"""動画・静止画クリップの編集データと FFmpeg 書き出し。時刻はミリ秒。"""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import MISSING, asdict, dataclass, fields, replace
import json
import math
import os
from pathlib import Path
import re
import subprocess
import tempfile

from PySide6.QtCore import QRect, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QImage, QPainter

from .atomic_output import atomic_output, publish_new_file
from .media_check import require_decodable_video, source_color
from .pipeline import BT709_FILTER, BT709_TAGS, ffmpeg_run, ffmpeg_start
from .disposal import own_work
from .save_location import NO_SPACE, full_folder_message, missing_folder, ready_work_folder, save_video, saving, usable_path, work_folder

EFFECTS = {"なし": "null", "モノクロ": "hue=s=0", "鮮やか": "eq=saturation=1.6",
           "セピア": "colorchannelmixer=.393:.769:.189:0:.349:.686:.168:0:.272:.534:.131",
           "明るく": "eq=brightness=0.12", "ぼかし": "gblur=sigma=5",
           "シャープ": "unsharp=5:5:1.3",
           "暖かい色": "colortemperature=temperature=4600:pl=0.4", "冷たい色": "colortemperature=temperature=12000:pl=0.4",
           "夕方の色": "colortemperature=temperature=3300:pl=0.5,eq=contrast=1.08:brightness=-0.03",
           # 昼の映像を、青く暗くして夜に見せる。赤と緑を落とし、青を残す
           "夜の色": "colorchannelmixer=.38:.1:0:0:.05:.45:.05:0:.05:.1:.72,eq=contrast=1.1:saturation=.75",
           "古い映画": "hue=s=0,colorchannelmixer=1.05:0:0:0:0:.96:0:0:0:0:.78,eq=contrast=0.92:brightness=0.02,noise=alls=16:allf=t,vignette=angle=PI/4.5"}
# 映像の向き。色のエフェクトと一緒に使える。大きさを合わせる前に掛かるので、回すと縦横も入れ替わる
UPRIGHT = "そのまま"
TURNS = {UPRIGHT: "null", "左右反転": "hflip", "上下反転": "vflip", "右回転": "transpose=clock", "左回転": "transpose=cclock",
         "半回転": "hflip,vflip", "右回転と左右反転": "transpose=clock,hflip", "左回転と左右反転": "transpose=cclock,hflip"}
_AXES = {UPRIGHT: (1, 0, 0, 1), "左右反転": (-1, 0, 0, 1), "上下反転": (1, 0, 0, -1), "右回転": (0, -1, 1, 0), "左回転": (0, 1, -1, 0),
         "半回転": (-1, 0, 0, -1), "右回転と左右反転": (0, 1, 1, 0), "左回転と左右反転": (0, -1, -1, 0)}


def turned(now, more):
    """向き now の映像を、さらに more だけ回す（返す）と、どの向きになるか。"""
    a, b, c, d = _AXES[more]
    e, f, g, h = _AXES[now]
    made = (a*e + b*g, a*f + b*h, c*e + d*g, c*f + d*h)
    return next(name for name, axes in _AXES.items() if axes == made)


SIZES = {"横  1280 × 720": (1280, 720), "縦  720 × 1280": (720, 1280),
         "正方形  1080 × 1080": (1080, 1080), "横  1920 × 1080": (1920, 1080),
         "縦  1080 × 1920": (1080, 1920)}
# 撮影や絵に、カメラが動いているような動きを付ける。1 枚の写真も、止まって見えなくなる
GLIDES = ("なし", "ゆっくり近づく", "ゆっくり離れる")
GLIDE_SIZE = .2  # 終わりまでに、どれだけ大きく（小さく）するか
# 録音に入った「ザー」「サー」という一定の音を、声を残して小さくする
# afftdn は音を 0.025 秒遅らせるので、終わりに足して、始めを同じだけ切る
QUIET = "apad=pad_dur=0.025,afftdn=nr=16:nf=-25,atrim=start=0.025,asetpts=PTS-STARTPTS,"
# 手ぶれ補正で、前後どれだけの秒をならすか。短いと揺れが残り、長いと、わざと振ったカメラの動きまで消える
STEADY_SECONDS = .67
MUSIC_FADE = 2  # BGM を、動画の終わりの何秒で小さくして終えるか
COLORS = {"白": "#ffffff", "黄": "#ffe66d", "水色": "#83eaff", "桃": "#ffaccd"}
JOINS = ("カット", "動作を合わせる", "クロスフェード")
POSITIONS = ("下", "中央", "上")
LETTERS = ("黒い下地", "黒い縁取り")  # 字幕の見せ方
IMAGES = {".png", ".jpg", ".jpeg", ".webp"}
HELD_NAME = "止めた絵 "  # freeze が、動画の 1 コマから作る画像の名前の始め
BLACK_NAME = "黒い画面.png"  # title_card が作る画像。消えていても、開くときに作り直せる


@dataclass(frozen=True)
class Clip:
    path: str
    length: int
    end: int
    audio: bool = False
    start: int = 0
    speed: float = 1
    volume: int = 100
    effect: str = "なし"
    fade: bool = False
    caption: str = ""
    position: str = "下"
    color: str = "白"
    font: int = 42
    join: str = "カット"
    overlap_ms: int = 350
    origin: str = "元動画"
    direction: str = ""
    brightness: int = 0
    contrast: int = 100
    saturation: int = 100
    denoise: bool = False
    source_size: str = ""
    source_fps: float = 0
    # チャットの頼みで、前のクリップから分けた続きか。フェードは分ける前の始めと終わりにだけ掛け、つなぎ目には掛けない。
    fade_through: bool = False
    # チャットで前半と後半に分けた組の印（chat_commands.Halves が書いて読む）。クリップに持たせ、元に戻す・保存・開き直しに付いていくようにする。
    halves: str = ""
    # フェードを掛ける側。空は始めと終わり、"in" は始めだけ、"out" は終わりだけ。
    fade_side: str = ""
    # 真ん中を何 % に拡大して映すか
    zoom: int = 100
    turn: str = UPRIGHT
    glide: str = GLIDES[0]
    hush: bool = False
    steady: bool = False
    letters: str = LETTERS[0]

    def filters(self):
        chain = [TURNS[self.turn], EFFECTS[self.effect]]
        if self.zoom != 100:
            chain.append(f"crop=iw*100/{self.zoom}:ih*100/{self.zoom}")
        if self.denoise:
            chain.append("hqdn3d=3:2:4:3")
        if (self.brightness, self.contrast, self.saturation) != (0,100,100):
            chain.append(f"eq=brightness={self.brightness/100}:contrast={self.contrast/100}:saturation={self.saturation/100}")
        return ",".join(chain)

    @property
    def still(self):
        return Path(self.path).suffix.lower() in IMAGES

    @property
    def duration(self):
        return (self.end - self.start) / self.speed / 1000

    def split(self, point):
        if not self.start + 50 <= point <= self.end - 50:
            raise ValueError("両側に 0.05 秒以上残る位置を選んでください。")
        whole = replace(self, halves="")  # 前半と後半の組の印は、分けた物に写さない
        return replace(whole, end=point), replace(whole, start=point, join="カット", fade_through=False)


@dataclass(frozen=True)
class Movie:
    clips: tuple = ()
    size: str = next(iter(SIZES))
    fps: float = 30
    music: str = ""
    level: int = 25
    # 縦横の比が違う映像を、余白を付けずに、はみ出す所を切って画面いっぱいに映すか
    fill: bool = False
    # 映画のように、画面の上と下に黒い帯を付けるか
    bars: bool = False

    def fades_through(self, i):
        """i 番目（0 から）のクリップと前のクリップのつなぎ目が、フェードを掛けない所か。間を切ったり並べ替えたりしたあとは掛ける。"""
        if not 0 < i < len(self.clips):
            return False
        a, b = self.clips[i-1:i+1]
        return b.fade_through and a.fade and b.fade and (a.path, a.end) == (b.path, b.start)

    def save(self, path):
        folder = Path(path).resolve().parent
        def local(name):
            source = Path(name)
            return str(source.relative_to(folder)) if source.is_relative_to(folder) else name
        data = asdict(self)
        for clip in data["clips"]:
            clip["path"] = local(clip["path"])
            for key,usual in (("fade_through",False),("halves",""),("fade_side",""),("zoom",100),("turn",UPRIGHT),("glide",GLIDES[0]),("hush",False),("steady",False),("letters",LETTERS[0])):
                if clip[key] == usual:
                    del clip[key]  # 使っていない編集は、この項目を知らない版でも開けるようにする
        if not self.fill:
            del data["fill"]
        if not self.bars:
            del data["bars"]
        if self.music:
            data["music"] = local(self.music)
        text = json.dumps({"movie_version": 1, **data}, ensure_ascii=False, indent=2)
        atomic_output(path, lambda tmp: Path(tmp).write_text(text, encoding="utf8"), ".json")

    @classmethod
    def load(cls, path):
        return cls.load_moved(path)[0]

    @classmethod
    def load_moved(cls, path):
        """保存した編集と、編集と同じフォルダーの同じ名前のファイルに替えた素材と BGM の名前を返す。"""
        data = read_edit(path)
        if not isinstance(data, dict) or data.pop("movie_version", None) != 1:
            raise ValueError("動画編集用のプロジェクトを選んでください。")
        folder = Path(path).resolve().parent
        check_items(cls, data, "この編集")
        if not isinstance(data["clips"], list):
            raise ValueError(f"この編集の素材の一覧（clips）を読み取れません。{BROKEN_EDIT}")
        for i, item in enumerate(data["clips"], 1):
            check_items(Clip, item, f"{i} 番目の素材")
            if item.get("effect") in TURNS and "turn" not in item:  # 1.5.93 までは、向きもエフェクトの 1 つとして保存していた
                item.update(effect="なし", turn=item["effect"])
        clips = [replace(Clip(**item), path=str(folder / item["path"])) for item in data["clips"]]
        if any(Path(c.path).name == BLACK_NAME and not Path(c.path).is_file() for c in clips):
            from .title_card import black_picture
            clips = [replace(c, path=black_picture()) if Path(c.path).name == BLACK_NAME and not Path(c.path).is_file() else c
                     for c in clips]
        data["clips"] = moved_beside(clips, folder)
        moved = [Path(a.path).name for a, b in zip(clips, data["clips"]) if a.path != b.path]
        if data.get("music"):
            music = folder / data["music"]
            beside = folder / music.name
            if not music.is_file() and beside.is_file():
                music = beside
                moved.append(music.name)
            data["music"] = str(music)
        movie = cls(**data)
        dimensions(movie.size)
        if type(movie.fps) not in (int,float) or not 1 <= movie.fps <= 120:
            raise ValueError(f"プロジェクトのフレームレート（いまは {movie.fps!r}）が使えません。"
                             "1〜120 の数にしてください。テキストエディターで fps の値を直すか、新しく作り直してください。")
        if type(movie.level) not in (int,float) or not 0 <= movie.level <= 100:
            raise ValueError(f"プロジェクトの BGM の音量（いまは {movie.level!r}）が使えません。"
                             "0〜100 の数にしてください。テキストエディターで level の値を直すか、新しく作り直してください。")
        if movie.music and not Path(movie.music).is_file():
            raise ValueError(f"BGM のファイル「{Path(movie.music).name}」が見つかりません（探した場所: {Path(movie.music).parent}）。プロジェクトと同じフォルダーに BGM を戻すか、BGM を選び直してください。")
        missing = list(dict.fromkeys(Path(c.path) for c in movie.clips if not Path(c.path).is_file()))
        if missing:
            names = "、".join(f"「{p.name}」" for p in missing)
            places = "、".join(dict.fromkeys(str(p.parent) for p in missing))
            # 同じ名前のファイルが隣にあるのに使わなかった物は、「同じフォルダーに戻す」では直らない
            unsure = "、".join(f"「{p.name}」" for p in missing if (folder / p.name).is_file())
            advice = (f"プロジェクトと同じフォルダーにある {unsure} は、同じ名前の別の動画かもしれないので使っていません。"
                      "素材を、探した場所に戻してから、もう一度開いてください。" if unsure else
                      "プロジェクトと同じフォルダーに素材を戻してから、もう一度開いてください。")
            raise ValueError(f"動画の素材 {len(missing)} 件が見つかりません: {names}（探した場所: {places}）。{advice}")
        for c in movie.clips:
            if not (all(type(x) is int for x in (c.start, c.end, c.length, c.volume, c.font))
                    and c.origin in ("元動画","生成","つなぎ","続き") and isinstance(c.direction,str)
                    and c.join in JOINS and type(c.zoom) is int and 100 <= c.zoom <= 300 and type(c.overlap_ms) is int and 50 <= c.overlap_ms <= 2000
                    and type(c.fade) is bool and type(c.fade_through) is bool and isinstance(c.halves,str) and c.fade_side in ("","in","out") and type(c.audio) is bool
                    and Path(c.path).is_file() and 0 <= c.start < c.end <= c.length <= 86400000
                    and c.end - c.start >= 50 and 0.5 <= c.speed <= 2 and 0 <= c.volume <= 200
                    and all(type(x) is int for x in (c.brightness,c.contrast,c.saturation))
                    and -100 <= c.brightness <= 100 and 0 <= c.contrast <= 200
                    and 0 <= c.saturation <= 200 and type(c.denoise) is bool
                    and c.effect in EFFECTS and c.turn in TURNS and c.glide in GLIDES and type(c.hush) is bool and type(c.steady) is bool and c.position in POSITIONS and c.color in COLORS and c.letters in LETTERS
                    and 16 <= c.font <= 96 and isinstance(c.caption, str)):
                raise ValueError(f"素材または設定を確認してください。{c.path}")
        return movie, list(dict.fromkeys(moved))


BROKEN_EDIT = ("ファイルが壊れているか、中身が書き換えられています。"
               "「編集の途中を保存」で保存した別のファイルを開くか、新しく作り直してください。")


def read_edit(path):
    """保存した編集の中身を読む。読めないときは、理由と次にすることを ValueError で返す。"""
    name = Path(path).name
    raw = Path(path).read_bytes()
    if not raw.strip():
        raise ValueError(f"「{name}」は空のファイルで、編集の内容が入っていません。"
                         "「編集の途中を保存」で保存した別のファイルを開くか、新しく作り直してください。")
    try:
        return json.loads(raw.decode("utf8"))
    except (ValueError, RecursionError) as exc:
        raise ValueError(f"「{name}」の内容を読み取れません。{BROKEN_EDIT}") from exc


def check_items(kind, item, label):
    """保存した項目 item から kind（Movie か Clip）を作れるかを確かめる。fps と level の値は、範囲と一緒に load_moved が見る。"""
    if not isinstance(item, dict):
        raise ValueError(f"{label}の内容を読み取れません。{BROKEN_EDIT}")
    known = {f.name: f for f in fields(kind)}
    unknown = "、".join(str(key)[:40] for key in list(item)[:100] if key not in known)[:200]
    if unknown:
        raise ValueError(f"{label}に、この版の MovieMaker では分からない項目があります（{unknown}）。"
                         "新しい版で保存した編集なら、MovieMaker を新しい版にしてから、もう一度開いてください。")
    needed = [f.name for f in known.values() if f.default is MISSING or f.name == "clips"]
    lost = "、".join(name for name in needed if name not in item)
    if lost:
        raise ValueError(f"{label}に、必要な項目がありません（{lost}）。{BROKEN_EDIT}")
    for name, value in item.items():
        if name in ("clips", "fps", "level"):
            continue
        wanted = (int, float) if known[name].type is float else (known[name].type,)
        if type(value) not in wanted:
            raise ValueError(f"{label}の {name} の値（いまは {repr(value)[:40]}）が使えません。{BROKEN_EDIT}")


def moved_beside(clips, folder):
    """元の場所に無い素材を、プロジェクトと同じフォルダーの同じ名前のファイルに替えて返す。

    別の動画を使わないよう、名前が 1 つに決まり、長さも同じで、ほかのクリップが使っていないファイルのときだけ替える。"""
    missing = {c.path for c in clips if not Path(c.path).is_file()}
    kept = {c.path for c in clips} - missing
    names = [os.path.normcase(Path(path).name) for path in missing]
    def look(path):
        beside = folder / Path(path).name
        if names.count(os.path.normcase(beside.name)) > 1 or not beside.is_file():
            return path
        try:
            if any(beside.samefile(other) for other in kept):
                return path
            length = probe(beside).length
        except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired):
            return path
        return str(beside) if all(abs(length - c.length) <= 100 for c in clips if c.path == path) else path
    with ThreadPoolExecutor(8) as pool:
        found = dict(zip(missing, pool.map(look, missing)))
    return tuple(replace(c, path=found.get(c.path, c.path)) for c in clips)


def dimensions(size):
    if size in SIZES:
        return SIZES[size]
    m = re.fullmatch(r"素材  (\d{1,4}) × (\d{1,4})",size)
    if m and all(16 <= int(v) <= 4096 and int(v)%2 == 0 for v in m.groups()):
        return tuple(map(int,m.groups()))
    raise ValueError("素材サイズが不正です。")


def source_format(info):
    line = next((line for line in info.splitlines() if "Video:" in line),"")
    pixels = re.search(r"\b([1-9]\d+)x([1-9]\d+)\b",line)
    fps = re.search(r"([\d.]+) fps",line)
    rate = float(fps.group(1)) if fps else 0
    nominal = re.search(r"([\d.]+) tbr",line)
    if nominal and abs(float(nominal.group(1))-rate)<.05:
        rate = float(nominal.group(1))
    size = ""
    if pixels:
        w,h = map(int,pixels.groups())
        if re.search(r"rotation of -?(90|270)\.00",info):
            w,h = h,w
        if 16 <= min(w,h) and max(w,h) <= 4096:
            size = f"素材  {w-w%2} × {h-h%2}"
    return size,rate if 1 <= rate <= 120 else 0


def probe(path):
    path = str(Path(path).resolve(strict=True))
    if Path(path).suffix.lower() in IMAGES:
        if QImage(path).isNull():
            raise ValueError("画像を開けません。")
        return Clip(path, 600000, 3000)
    result = ffmpeg_run(["-nostdin", "-hide_banner", "-i", path], capture_output=True, timeout=15)
    info = result.stderr.decode(errors="replace")
    match = re.search(r"Duration: (\d+):(\d+):([\d.]+)", info)
    if not match or "Video:" not in info:
        raise ValueError(f"動画を読み込めません。{path}")
    h, m, s = map(float, match.groups())
    length = round((3600 * h + 60 * m + s) * 1000)
    if not 50 <= length <= 86400000:
        raise ValueError("0.05 秒以上、24 時間以内の素材を選んでください。")
    size,rate = source_format(info)
    return Clip(path, length, length, "Audio:" in info,source_size=size,source_fps=rate)


def probe_all(paths):
    """素材をまとめて調べ、使える物と、使えない物の（場所, 理由）を、渡した順に返す。

    1 件ずつ待つと、何十本も足すときに画面が何秒も止まるので、並べて調べる。"""
    def look(path):
        try:
            return probe(path)
        except FileNotFoundError:
            return "ファイルが見つかりません。移動か削除をしていないか確かめてください。"
        except subprocess.TimeoutExpired:
            return "調べるのに時間がかかりすぎました。この PC のフォルダーに写してから追加してください。"
        except OSError:
            return "ファイルを開けません。ほかのアプリで開いていないか、読み取りが許されているかを確かめてください。"
        except (ValueError, RuntimeError) as exc:
            return str(exc)
    paths = list(paths)
    with ThreadPoolExecutor(8) as pool:
        found = list(pool.map(look, paths))
    return (tuple(clip for clip in found if isinstance(clip, Clip)),
            [(path, reason) for path, reason in zip(paths, found) if not isinstance(reason, Clip)])


def bar_height(w, h):
    """上と下に付ける黒い帯の高さ。横長の画面では、残る映像が映画の比（2.39:1）になる。縦長と正方形と、もともと 2.39:1 より横長の画面では、高さの 1 割。"""
    wide = (h - w / 2.39) / 2
    return round((wide if w > h and wide > 0 else h * .1) / 2) * 2


def caption_image(clip, width, height, bar=0):
    """字幕の絵。bar は上と下の黒い帯の高さで、字が帯の境目に掛からないよう、映像の側に寄せる。"""
    image = QImage(width, height, QImage.Format.Format_ARGB32)
    image.fill(Qt.GlobalColor.transparent)
    painter = QPainter(image)
    try:
        font = QFont()
        font.setBold(True)
        font.setPixelSize(round(clip.font * min(width, height) / 720))
        painter.setFont(font)
        flags = Qt.AlignmentFlag.AlignCenter.value | Qt.TextFlag.TextWrapAnywhere.value
        bounds = painter.boundingRect(QRect(0, 0, int(width * .86), height), flags, clip.caption)
        if bounds.height() > (height - bar * 2) * .85:
            raise ValueError("字幕が画面に収まりません。分割するか文字を小さくしてください。")
        y = {"上": bar + height // 15, "中央": (height - bounds.height()) // 2,
             "下": height - bar - height // 15 - bounds.height()}[clip.position]
        bounds.moveTo((width - bounds.width()) // 2, y)
        if clip.letters == LETTERS[1]:
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            edge = max(1.5, font.pixelSize() * .09)
            painter.setPen(QColor(0, 0, 0))
            for step in range(32):  # 少しずつずらして重ね、折り返した字にも同じ太さの縁を付ける
                angle = math.tau * step / 32
                painter.drawText(QRectF(bounds).translated(edge * math.cos(angle), edge * math.sin(angle)), flags, clip.caption)
        else:
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(0, 0, 0, 180))
            painter.drawRoundedRect(bounds.adjusted(-12, -6, 12, 6), 7, 7)
        painter.setPen(QColor(COLORS[clip.color]))
        painter.drawText(bounds, flags, clip.caption)
    finally:
        painter.end()
    return image


def run_ffmpeg(args, cancelled, folder=None):
    with tempfile.TemporaryFile() as log:
        with ffmpeg_start(["-nostdin", "-v", "error", "-y", *args], stdout=subprocess.DEVNULL, stderr=log, cwd=folder) as proc:
            while proc.poll() is None:
                if cancelled():
                    proc.kill()
                    raise InterruptedError("書き出しを中止しました。")
                try:
                    proc.wait(.15)
                except subprocess.TimeoutExpired:
                    pass
            if proc.returncode:
                log.seek(0)
                text = log.read().decode(errors="replace")[:1600]
                if NO_SPACE not in text:
                    # 作業用のフォルダーの空きが無いと、ffmpeg は理由も書き残せない。少し書いて確かめる
                    try:
                        log.write(bytes(65536))
                        log.flush()
                    except OSError as exc:
                        raise ValueError(full_folder_message(tempfile.gettempdir())) from exc
                raise ValueError(text or "変換に失敗しました。")


def same_motion(movie, row, progress, cancelled):
    """row 番目（0 から）の終わりと次のクリップの始まりに、重なる動きがあるか。AI も GPU も使わない。"""
    a, b = movie.clips[row:row+2]
    limit = min(round(movie.fps), round(a.duration*movie.fps)//3, round(b.duration*movie.fps)//3)
    if limit < 3 or a.still or b.still:
        return False
    progress("前後の動画に重複する動作があるか確認中")
    with work_folder("motion-") as tmp:
        def sample(clip, tail):
            first = (clip.end/1000-limit*clip.speed/movie.fps) if tail else clip.start/1000
            clip = before_joint(clip)
            out = Path(tmp)/"edge.gray"
            args, timing, _ = reading(clip, max(clip.start/1000, first), movie.fps, alone=True)
            run_ffmpeg([*args,"-i",clip.path,
                        "-vf",f"{timing},{clip.filters()},scale=48:32:flags=area,format=gray",
                        "-frames:v",str(limit),"-f","rawvideo",str(out)],cancelled)
            data = out.read_bytes()
            return [data[j:j+1536] for j in range(0,len(data),1536)]
        return bool(overlap_frames(sample(a,True),sample(b,False)))


def continue_movie(movie, row, path, bridge, prompt, seconds, engine, progress, cancelled, auto=False):
    """Write an independent, silent insert. Never modify either source file."""
    from .ai_movie import generate
    from .instruction import Request
    from secrets import randbelow
    if not 0 <= row < len(movie.clips) - int(bridge):
        raise ValueError("つなぐ位置を選んでください。")
    if not prompt.strip() or not 1 <= seconds <= 4 or engine not in ("h3", "wan14i"):
        raise ValueError("動作、秒数、動画モデルを確認してください。")
    if lost := missing_folder(path):
        raise ValueError(lost)
    ready_work_folder(path)
    path = usable_path(path)
    def check():
        if cancelled():
            raise InterruptedError("生成を中止しました。")
    if bridge and auto and same_motion(movie,row,progress,cancelled):
        return None
    with saving(path, tempfile.gettempdir()), own_work(tempfile.TemporaryDirectory(prefix="motion-")) as tmp:
        # モデルの描く大きさと、その中央の、できる動画（下の size）に重なる所。その中に収めておくと、余白だけが切り落とされる
        drawn = (dict(wide=(864,480,"852:480"),tall=(480,864,"480:852"),square=(640,640,"640:640")) if engine=="h3" else
                 dict(wide=(832,480,"832:468"),tall=(480,832,"468:832"),square=(624,624,"624:624")))
        def edge(clip, tail):
            check()
            n = 5 if tail else 1
            start = max(clip.start/1000, clip.end/1000-n*clip.speed/16) if tail else clip.start/1000
            color = held_color(clip) if held(clip) else "" if clip.still else source_color(clip.path)
            clip = before_joint(clip)
            args, timing, _ = reading(clip, start, 16, alone=True)
            orient = dimensions(movie.size)
            wide, tall = orient[0]>orient[1], orient[0]<orient[1]
            w, h, fit = drawn["wide" if wide else "tall" if tall else "square"]
            filt = (f"{color and color+','}{timing},{clip.filters()},"
                    + ",".join(fitted(*map(int, fit.split(":")), movie.fill)) + f",pad={w}:{h}:(ow-iw)/2:(oh-ih)/2,"
                    "setsar=1,tpad=stop_mode=clone:stop_duration=1,fps=16")
            pattern = str(Path(tmp)/("prev%d.png" if tail else "next%d.png"))
            run_ffmpeg(args+["-i",clip.path,"-vf",filt,"-frames:v",str(n),pattern],cancelled)
            paths = [pattern%i for i in range(1,n+1)]
            if not all(Path(p).is_file() for p in paths):
                raise ValueError("区間の端を読み込めません。開始・終了位置を調整してください。")
            return paths
        progress("前後の動画から、つなぐコマを取り出し中")
        first = edge(movie.clips[row], True)[-1]
        last = edge(movie.clips[row+1], False)[0] if bridge else ""
        w, h = dimensions(movie.size)
        size = ((1280,720) if w>h else (720,1280) if h>w else (720,720)) if engine=="h3" else (832,468) if w>h else (468,832) if h>w else (624,624)
        req = Request(prompt,None,seconds,24 if engine=="h3" else 16,str(path),size=size,engine=engine,seed=randbelow(2**31),reference=first)
        def write(dest):
            generate(req,dest,check,lambda a,b:progress(f"{a}  {b}"),ending=last)
            require_decodable_video(dest)
            check()
        path = save_video(path,write,publish=publish_new_file,check=check)
    return replace(probe(path),origin="つなぎ" if bridge else "続き",direction=prompt)


def overlap_frames(left, right):
    """Compare entire candidate overlaps and motion, not just the two end frames."""
    def error(a, b):
        return sum(abs(x-y) for x, y in zip(a, b)) / len(a)

    best = None
    for count in range(3, min(len(left), len(right)) + 1):
        a, b = left[-count:], right[:count]
        movement = max(error(a[0], f) for f in a)
        if movement < 1.5:
            continue
        costs = [error(x, y) for x, y in zip(a, b)]
        score = sum(costs) / count
        if max(costs) < 14 and score < min(7, movement * .5):
            candidate = (score, -count)
            if best is None or candidate < best:
                best = candidate
    return -best[1] if best else 0


def join_parts(movie, root, progress, cancelled, preview):
    """Use exact frame counts and the same overlap for sound and picture."""
    fps = movie.fps
    lengths = [max(1, round(c.duration * fps)) for c in movie.clips]
    overlaps = [0]
    inputs, graph = [], []

    def samples(i, first, count):
        raw = root / "match.gray"
        run_ffmpeg(["-ss", str(first/fps), "-i", str(root/f"part{i}.mkv"),
                    "-frames:v", str(count), "-vf", "scale=48:32:flags=area,format=gray",
                    "-f", "rawvideo", str(raw)], cancelled)
        data = raw.read_bytes()
        stride = 48*32
        return [data[j:j+stride] for j in range(0, len(data)-stride+1, stride)]

    for i, clip in enumerate(movie.clips):
        inputs += ["-threads", "1", "-i", str(root/f"part{i}.mkv")]
        samples_count = round(lengths[i]*48000/fps)
        graph += [f"[{i}:a]aformat=channel_layouts=stereo,apad,atrim=end_sample={samples_count},asetpts=PTS-STARTPTS[a{i}]"]
        if not i:
            continue
        limit = min(lengths[i-1]//3, lengths[i]//3)
        n = 0
        if clip.join == "動作を合わせる" and limit >= 3:
            limit = min(limit, round(fps))
            n = overlap_frames(samples(i-1, lengths[i-1]-limit, limit), samples(i, 0, limit))
            progress(f"つなぎ目 {i}  " + (f"重複 {n} フレーム" if n else "一致なし・カット"))
        elif clip.join == "クロスフェード":
            n = min(limit, round(clip.overlap_ms*fps/1000))
        overlaps.append(n)
    if not any(overlaps):
        return None
    total = lengths[0]
    a = "a0"
    for i, n in enumerate(overlaps[1:], 1):
        graph.append(f"[{a}][a{i}]" + (f"acrossfade=ns={round(n*48000/fps)}" if n else "concat=n=2:v=0:a=1") + f"[m{i}]")
        a = f"m{i}"
        total += lengths[i]-n
    label = f"映像・音声のつなぎを調整中  {total/fps:.2f} 秒"
    progress(label)
    sound = root / "joined.wav"
    run_ffmpeg(inputs + ["-filter_complex_threads","1","-filter_complex",";".join(graph), "-map", f"[{a}]",
                         "-t", str(total/fps), "-c:a","pcm_s16le", "-rf64","auto", str(sound)], cancelled)
    # 映像は、重なる所と、その間を 1 つずつ作ってからつなぐ。全部のクリップを 1 回で重ねると、
    # 順番を待つコマがメモリーに溜まり、30 本ほどで足りなくなる。
    pieces = []
    def piece(parts, count):
        """parts は（クリップの番号, 始めのコマ）。2 つなら重ねて、count コマの映像を作る。"""
        args, chain = [], []
        for k, (i, first) in enumerate(parts):
            # コマの時刻は 1 ミリ秒に丸められているので、半コマ手前から読む
            args += ["-threads","1", *(["-ss", str((first-.5)/fps)] if first else []), "-i", str(root/f"part{i}.mkv")]
            chain.append(f"[{k}:v]setpts=PTS-STARTPTS,format=yuv444p,fps={fps},trim=end_frame={count}[p{k}]")
        mixed = "[p0]" if len(parts) == 1 else f"[p0][p1]xfade=transition=fade:duration={count/fps}:offset=0,"
        # つないだあとも、各クリップと同じ BT.709 の色空間の情報を付ける。
        chain.append(f"{mixed}{BT709_FILTER}[out]")
        name = f"piece{len(pieces)}.mkv"
        run_ffmpeg(args + ["-filter_complex_threads","1","-filter_complex",";".join(chain), "-map","[out]",
                           "-frames:v", str(count), "-c:v","libx264","-pix_fmt","yuv420p",*BT709_TAGS,"-preset","veryfast",
                           "-crf","23" if preview else "17", str(root/name)], cancelled)
        pieces.append(f"file {name}\nduration {count/fps:.6f}")
    for i, n in enumerate(overlaps):
        progress(f"{label}  （{i+1} / {len(lengths)}）")
        if n:
            piece([(i-1, lengths[i-1]-n), (i, 0)], n)
        after = overlaps[i+1] if i+1 < len(overlaps) else 0
        piece([(i, n)], lengths[i]-n-after)
    listing = root / "pieces.txt"
    listing.write_text("\n".join(pieces), encoding="ascii")
    joined = root / "joined.mkv"
    run_ffmpeg(["-f","concat","-i",str(listing), "-i",str(sound), "-map","0:v","-map","1:a","-c","copy", str(joined)], cancelled)
    return joined


def both_sides(path):
    """音がモノラルなら、左右に同じ大きさで置くフィルターを返す。

    ffmpeg に任せて 2 チャンネルにすると、音が約 3 dB 小さくなる。"""
    try:
        result = ffmpeg_run(["-nostdin", "-hide_banner", "-i", str(path)], capture_output=True, timeout=15)
    except subprocess.TimeoutExpired:
        return ""  # 遅い保存先。音が小さくなるだけなので、書き出しは続ける
    # 題名や説明にも「Audio:」や「mono」と書けるので、音の流れを表す行だけを読む
    sound = re.search(r"^\s*Stream #\d+:\d+[^\n]*?: Audio: ([^\n]*)", result.stderr.decode(errors="replace"), re.M)
    return ",pan=stereo|c0=c0|c1=c0" if sound and re.search(r"Hz, (?:mono|1 channels)\b", sound[1]) else ""


# ファイルに書かれた時刻のまま読む。付けないと、音が先に始まる .ts や .mpg で映像だけを読んだときに、
# ffmpeg が時刻の始まりを映像に合わせ直し、音も読む書き出しと違うコマになる。
WRITTEN_TIME = ["-copyts"]


def begins_at(header):
    """ffmpeg の出した説明 header から、ファイルの始まりの時刻（音と映像の早いほう、秒）を返す。"""
    found = re.search(r"^\s*Duration:[^\n]*?start: (-?[\d.]+)", header, re.M)  # 題名にも同じ字を書ける
    return float(found[1]) if found else 0


def reading_point(path, start):
    """start 秒に映っているコマから読めるように、ffmpeg に渡す読み始めの秒を返す。

    コマの間が長く空く動画（画面の録画など）では、start まで飛ばすと、空いた所の先のコマから始まることがある。
    最初のコマの時刻を見て、start より後なら、手前へ戻る。"""
    back = 1
    at = start
    while at > 0:
        try:
            result = ffmpeg_run(["-nostdin", "-hide_banner", *WRITTEN_TIME, "-noaccurate_seek", "-ss", f"{at:.6f}", "-i", str(path),
                                 "-map", "0:v:0", "-vf", "showinfo", "-frames:v", "1", "-f", "null", "-"],
                                capture_output=True, timeout=15)
        except subprocess.TimeoutExpired:
            return at  # 遅い保存先。書き出しは続ける
        said = result.stderr.decode(errors="replace")
        first = re.search(r"pts_time:\s*(-?[\d.]+)", said)
        # 終わりの近くでは、読めるコマが無いこともある。そのときも、手前へ戻る
        if first and float(first[1]) - begins_at(said) <= start + .05:
            return at
        at = max(0, start - back)
        back *= 2
    return 0


def written_clocks(data):
    """.ts か .m2ts の一部 data から、書かれている時計の値（PCR）の（場所, 番組の番号, 値）を順に返す。形が違えば None。"""
    # 1 つの包みは 188 バイトで、.m2ts は前に 4 バイトが付く。どちらも同じ字（0x47）で始まる
    found = next(((first, unit) for unit in (188, 192) for first in range(min(unit, len(data)))
                  if data[first:first + unit * 5:unit] == b"G" * 5), None)
    if not found:
        return None
    first, unit = found
    return [(p, (data[p + 1] & 0x1F) << 8 | data[p + 2], int.from_bytes(data[p + 6:p + 11], "big") >> 7)
            for p in range(first, len(data) - 11, unit)
            if data[p] == 0x47 and data[p + 3] & 0x20 and data[p + 4] >= 7 and data[p + 5] & 0x10]


def times_go_back(path):
    """.ts や .m2ts の時刻が途中で前に戻るなら、戻る所の手前の（バイトの位置, 始まりからの秒）を返す。戻らなければ None。

    2 本をそのままつないだ物で起きる。戻る所があると、ffmpeg は秒の指定で正しい所へ飛べない。
    全部を読むと大きい録画で時間がかかるので、64 か所を 256 KB ずつ見て、書かれている時計の値を比べる。
    16 MB までの動画は全部を見る。"""
    count, window = 64, 1 << 18
    # 時計は約 26 時間で 0 に戻る。それは ffmpeg が直すので、戻った所に数えない
    turn = 1 << 33
    begun, last = {}, {}
    try:
        with open(path, "rb") as file:
            def look(at):
                file.seek(at)
                return written_clocks(file.read(window))
            size = os.fstat(file.fileno()).st_size
            step = max(window, (size - window) / (count - 1))
            for i in range(count):
                if (at := int(i * step)) >= size:
                    break
                clocks = look(at)
                if clocks is None and not i:
                    return None  # .ts ではない
                for p, key, now in clocks or ():
                    begun.setdefault(key, now)
                    if key not in last or (now - last[key][1]) % turn <= turn // 2:
                        last[key] = at + p, now
                        continue
                    # 戻る所は、手前に見た所（low）からここ（high）までの間にある。半分ずつに絞る
                    (low, before), high = last[key], at + p
                    while high - low > window:
                        middle = (low + high) // 2
                        seen = [(middle + q, value) for q, other, value in look(middle) or () if other == key and middle + q < high]
                        if not seen:
                            break
                        for place, value in seen:
                            if (value - before) % turn > turn // 2:
                                high = place
                                break
                            low, before = place, value
                    return low, (before - begun[key]) % turn / 90000
    except OSError:
        return None
    return None


def before_joint(clip):
    """時刻が途中で戻る動画のうち、戻る所より十分に手前だけを使うクリップを、手前の部分だけを読むクリップにして返す。

    飛ばして読めるので、大きい録画でも待たない。ファイルの全部を渡して飛ばすと、同じ時刻を持つ後ろの動画の絵が出る。
    映像と音は少し前後して入っているので、戻る所の手前の 5 秒に掛かるクリップは、そのまま返す（先頭から読む）。"""
    back = None if clip.still else times_go_back(clip.path)
    if not back or clip.end / 1000 > back[1] - 5:
        return clip
    # subfile は、ファイルの一部だけを 1 つの動画として読む ffmpeg の書き方
    return replace(clip, path=f"subfile,,start,0,end,{back[0]},,:{clip.path}")


def moved_earlier(path, stream):
    """stream（"v" は映像、"a" は音）だけを先頭から読むと、ffmpeg が時刻を何秒早めるかを返す。

    .ts では、もう片方が先に始まっていても、時刻の始まりを、読む物に合わせ直すため。"""
    show = "showinfo" if stream == "v" else "ashowinfo"
    def first(*args):
        said = ffmpeg_run(["-nostdin", "-hide_banner", *args, "-i", str(path), "-map", f"0:{stream}:0",
                           f"-{stream}f", show, f"-frames:{stream}", "1", "-f", "null", "-"],
                          capture_output=True, timeout=15).stderr.decode(errors="replace")
        found = re.search(r"pts_time:\s*(-?[\d.]+)", said)
        return float(found[1]) - (begins_at(said) if args else 0) if found else 0
    try:
        return first(*WRITTEN_TIME) - first()
    except subprocess.TimeoutExpired:
        return 0  # 遅い保存先。書き出しは続ける


def reading(clip, start, fps, alone=False):
    """クリップの start 秒から終わりまでを読む（ffmpeg に渡す読み始め, 時刻を直すフィルター, 読み始めから start までの秒）を返す。

    書き出しと、「続き」「間」の手がかりのコマが、同じ時刻に同じ絵になるよう、どちらもこれを使う。
    alone は、音を読まずに映像だけを読むときに付ける。"""
    if clip.still:
        return [], f"setpts=(PTS-STARTPTS)/{clip.speed}", 0
    # 時刻が途中で戻る動画は、飛ばさずに先頭から読む。時刻は ffmpeg が続きの値に直しながら読む。
    broken = (start > 0 or alone) and times_go_back(clip.path)
    begin = 0 if broken else reading_point(clip.path, start)
    lead = start - begin
    # 先頭から読むときは飛ばさない。「-ss 0」でも、flv は次のキーフレームまで飛び、先頭が欠ける。
    args = ["-noaccurate_seek", "-ss", f"{begin:.6f}"] if begin else []
    if alone:
        header = ffmpeg_run(["-nostdin", "-hide_banner", "-i", clip.path], capture_output=True, timeout=15).stderr.decode(errors="replace")
        if broken:  # 書かれた時刻のままでは、戻った所から先が使えない
            lead = start - moved_earlier(clip.path, "v")
        else:
            args, lead = WRITTEN_TIME + args, start + begins_at(header)
    # start を時刻 0 にする。最初のコマや音がそれより後にあっても、0 へ詰めない（詰めると、映像と音がずれる）。
    # 手前から読んだコマのうち、start に映っている 1 枚は残す（映像が先に終わっていれば、最後のコマを続ける）。
    # 終わりより先のコマは、次のクリップの分なので使わない。
    # 絵が長く止まる所では、1 コマを何百回も繰り返す。fps にまとめて作らせると、作ったコマが全部メモリーに溜まる。
    # 小さな絵（nullsrc）を時計にして、1 コマずつ進める。
    return args, (f"setpts=(PTS-{lead}/TB)/{clip.speed},tpad=stop=-1:stop_mode=clone[picture];nullsrc=s=16x16:r={fps}[clock];"
                  f"[clock][picture]streamselect=inputs=2:map=1,fps={fps}:start_time=0,trim=end={(clip.end / 1000 - start) / clip.speed}"), lead


def sound_missing(clip, args, need, listing, cancelled):
    """args の読み始めから need 秒までに、音の無い所が 1 秒より長くあるか。中身は開かず、音の時刻の一覧だけを見る。

    そこを映像と一緒に読むと、ffmpeg は音の続きを探して先まで読み、その間の映像のコマをメモリーに溜める。
    音の後ろに残る動画が短ければ、溜まるコマも少ないので、無い所には数えない。"""
    begin = float(args[-1]) if args else 0
    left = clip.length / 1000 - begin
    if left <= 1:
        return False
    try:
        # 映像も一緒に写し、need 秒で映像が終わったら止める。音だけを待つと、動画の終わりまで読む
        run_ffmpeg([*args, "-i", clip.path, "-map", "0:v:0", "-map", "0:a:0", "-c", "copy", "-shortest",
                    "-t", str(need + .5), "-f", "framecrc", str(listing)], cancelled)
    except ValueError:
        return False  # 写せない形式。書き出しは続ける
    heard, scale = 0, 0
    with listing.open(encoding="utf8", errors="replace") as lines:
        for line in lines:
            if line.startswith("#tb 1:"):
                top, bottom = line[6:].split("/")
                scale = int(top) / int(bottom)
            elif line.startswith("1,"):
                _, dts, _, length = line.split(",")[:4]
                if not dts.strip().lstrip("-").isdigit():
                    return False  # 時刻の無い形式
                if int(dts) * scale - heard > 1:
                    return True
                heard = max(heard, (int(dts) + int(length)) * scale)
    return heard < need + .1 and left - heard > 1


def held(clip):
    """動画の途中で止めた絵（freeze が作る画像）か。"""
    return Path(clip.path).name.startswith(HELD_NAME)


def held_color(clip):
    """止めた絵を、元の動画と同じ色の持ち方（名前の終わりの行列）に戻すフィルター。

    効果は色の持ち方で掛かり方が変わるので、画像のまま掛けると、止まる所で色が変わる。"""
    found = re.search(r" (bt709|bt2020)(?: \(\d+\))?$", Path(clip.path).stem)
    matrix, name = {"bt709": ("bt709", "bt709"), "bt2020": ("bt2020", "bt2020nc")}[found[1]] if found else ("bt601", "smpte170m")
    return f"scale=out_color_matrix={matrix}:out_range=tv:flags=accurate_rnd+full_chroma_int,format=yuv420p,setparams=colorspace={name}"


def gliding(movie, i):
    """i 番目（0 から）のクリップに、ゆっくり近づく（離れる）動きを付けるフィルター。動きが無ければ空。

    1 本の映像を途中で分けただけのクリップと、そこで止めた絵は、切れ目で動きが戻らないように、続けて 1 つの動きにする。"""
    clips, clip = movie.clips, movie.clips[i]
    if clip.glide == GLIDES[0]:
        return []
    def follows(at):
        a, b = clips[at-1:at+1]
        goes_on = a.path == b.path and a.end <= b.start or held(a) or held(b)
        return goes_on and (a.glide, a.zoom, a.turn, b.join) == (b.glide, b.zoom, b.turn, "カット")
    first = last = i
    while first > 0 and follows(first):
        first -= 1
    while last + 1 < len(clips) and follows(last + 1):
        last += 1
    counts = [max(1, round(c.duration * movie.fps)) for c in clips[first:last+1]]
    share = f"(on-1+{sum(counts[:i-first])})/{max(1, sum(counts) - 1)}"  # on は、1 から数えたコマの番号
    size = f"(1+{GLIDE_SIZE}*{share})" if clip.glide == GLIDES[1] else f"(1+{GLIDE_SIZE}*(1-{share}))"
    corners = ":".join(f"x{n}='W/2{x}W/2/{size}':y{n}='H/2{y}H/2/{size}'" for n, (x, y) in enumerate(("--", "+-", "-+", "++")))
    # 切り取る場所を整数の画素でそろえると、ゆっくりした動きが震えて見える。画素の間も補う perspective で動かす
    return [f"fps={movie.fps}", f"perspective={corners}:interpolation=cubic:sense=source:eval=frame"]


def fitted(w, h, fill):
    """映像を w×h に合わせるフィルター。fill なら、縦横の比が違うときに、余白を付けずに真ん中を切り取る。"""
    if fill:
        return f"scale={w}:{h}:force_original_aspect_ratio=increase:force_divisible_by=2", f"crop={w}:{h}"
    return f"scale={w}:{h}:force_original_aspect_ratio=decrease:force_divisible_by=2", f"pad={w}:{h}:(ow-iw)/2:(oh-ih)/2"


def steadying(args, filters, w, h, fps, folder, cancelled):
    """手ぶれを直すフィルターを返す。先に filters までの絵を 1 回読み、揺れを folder に書き出しておく。

    ファイルの場所に「:」などがあると、フィルターの書き方が壊れるので、folder の中の名前だけで渡す。"""
    limit = f"maxshift={max(w, h)//12}:maxangle=.1"  # 揺れの大きな所に合わせて、全体を拡大しすぎない
    try:
        run_ffmpeg([*args, "-filter_complex_threads", "1", "-filter_complex",
                    "[0:v:0]"+",".join([*filters, "vidstabdetect=shakiness=6:accuracy=12:result=shake.trf[v]"]),
                    "-map", "[v]", "-f", "null", "-"], cancelled, folder)
    except ValueError as exc:
        if "vidstab" in str(exc):
            raise ValueError("この PC の ffmpeg では、手ぶれを直せません。「手ぶれを補正」を外して、書き出してください。") from exc
        raise
    return f"vidstabtransform=input=shake.trf:smoothing={max(2, round(STEADY_SECONDS*fps))}:optzoom=1:interpol=bicubic:{limit}"


def render(movie, destination, progress=lambda text: None, cancelled=lambda: False, preview=False):
    if not movie.clips:
        raise ValueError("素材を追加してください。")
    if lost := missing_folder(destination):  # 全部のクリップを処理したあとで断らない
        raise ValueError(lost)
    if not preview:
        destination = usable_path(destination)
    ready_work_folder(destination)
    w, h = dimensions(movie.size)
    if preview:
        scale = 640 / max(w, h)
        w, h = (round(x * scale / 2) * 2 for x in (w, h))
    fps = movie.fps
    with saving(working=tempfile.gettempdir()), own_work(tempfile.TemporaryDirectory(prefix="movie-cut-")) as folder:
        root = Path(folder)
        parts = []
        for i, c in enumerate(movie.clips):
            if cancelled():
                raise InterruptedError("書き出しを中止しました。")
            progress(f"クリップ {i + 1} / {len(movie.clips)} を処理中")
            duration = max(1, round(c.duration * fps)) / fps
            source = str(Path(c.path).resolve(strict=True))
            c = before_joint(replace(c, path=source))
            args, timing, lead = reading(c, c.start / 1000, fps)
            if c.still:
                args = ["-loop", "1", "-framerate", str(fps)]
            path = c.path
            sound = 0  # 音を読む入力の番号
            if c.audio and not c.still:
                broken = times_go_back(path)
                if broken and c.start or sound_missing(c, args, lead + (c.end - c.start) / 1000, root / "sound.txt", cancelled):
                    # 映像と音を別々に開き、どちらも片方を待たずに読む。時刻は、両方をファイルに書かれた時刻でそろえる。
                    # 時刻が途中で戻る動画は、一緒に読むと、つなぎ目で前後する映像と音を ffmpeg が 2 回直し、
                    # 何秒もずれることがある。別々に直させて、始まりだけをそろえる
                    args, timing, lead = reading(c, c.start / 1000, fps, alone=True)
                    args += ["-i", path, *args]
                    sound = 1
                    if broken:
                        lead = c.start / 1000 - moved_earlier(path, "a")
            args += ["-i", path]
            color = held_color(c) if held(c) else "" if c.still else source_color(source)
            size, frame = fitted(w, h, movie.fill)
            filters = [*([color] if color else []), timing, c.filters(), size]
            at = len(filters)  # 手ぶれを直すフィルターを入れる場所。書き出す大きさにしてから調べると、大きな映像でも速い
            filters += [*gliding(movie, i), frame, "setsar=1", f"fps={fps}",
                       f"tpad=stop_mode=clone:stop_duration={duration}"]
            quieter = ""  # 画面が暗くなる所では、音も一緒に小さくする
            if c.fade:
                fade = min(.4, duration / 3)
                if c.fade_side != "out" and not movie.fades_through(i):
                    filters.append(f"fade=in:d={fade}")
                    quieter += f",afade=t=in:d={fade}"
                if c.fade_side != "in" and not movie.fades_through(i + 1):
                    filters.append(f"fade=out:st={duration-fade}:d={fade}")
                    quieter += f",afade=t=out:st={duration-fade}:d={fade}"
            # 素材ごとに行列が違うと、つないだ境目で色が変わる。どのクリップも BT.709 にそろえて書き出す。
            filters.append(BT709_FILTER)
            if c.steady and not c.still:
                progress(f"クリップ {i + 1} / {len(movie.clips)} の手ぶれを調べています")
                filters[at:at] = [steadying(args, filters[:at], w, h, fps, root, cancelled)]
            bar = bar_height(w, h) if movie.bars else 0
            if bar:
                filters += [f"drawbox=0:{y}:{w}:{bar}:black:fill" for y in (0, h - bar)]
            graph = "[0:v:0]" + ",".join(filters)
            if c.caption.strip():
                png = root / "caption.png"
                if not caption_image(c, w, h, bar).save(str(png)):
                    raise OSError("字幕を作成できません。")
                args += ["-i", str(png)]
                # 字幕も映像と同じ行列で変換する。既定の変換は BT.601 で、字の色がずれる。
                graph += (f"[base];[{sound + 1}:v]scale=out_color_matrix=bt709:out_range=tv:flags=accurate_rnd+full_chroma_int,"
                          "format=yuva420p[text];[base][text]overlay=0:0")
            graph += "[v]"
            # 音は映像と別の組み立てにする。1 つにすると、映像が届くまで音がためられ、.mpg の途中から読んで
            # 最初の音が壊れているときに、形の違う音が混ざって失敗する。
            if c.audio and not c.still:
                voice = (f"[{sound}:a:0]atrim=start={lead}:end={lead + (c.end - c.start) / 1000},asetpts=PTS-{lead}/TB,"
                         f"aresample=async=1:first_pts=0,{QUIET if c.hush else ""}atempo={c.speed},volume={c.volume/100}{both_sides(c.path)}{quieter},apad[a]")
            else:
                voice = "anullsrc=r=48000:cl=stereo[a]"
            part = f"part{i}.mkv"
            run_ffmpeg(args + ["-filter_complex_threads", "1", "-filter_complex", graph, "-filter_complex", voice,
                               "-map", "[v]", "-map", "[a]", "-t", str(duration),
                               "-c:v", "libx264", "-preset", "veryfast", "-crf", "24" if preview else "18",
                               "-pix_fmt", "yuv420p", *BT709_TAGS, "-c:a", "pcm_s16le", "-ar", "48000", "-ac", "2",
                               # 絵が 10 秒より長く止まると、ffmpeg は次の絵を待たずに音だけを先に書き、
                               # あとから書いた映像の時刻が、つなぐときに乱れる。0 は、必ず待って時刻の順に書く指定
                               "-max_interleave_delta", "0",
                               str(root / part)], cancelled, *([root] if c.steady and not c.still else []))
            parts.append("file " + part)
        listing = root / "clips.txt"
        listing.write_text("\n".join(parts), encoding="ascii")
        progress("映像と音声を結合中")
        args = ["-f", "concat", "-i", str(listing)]
        long = sum(max(1, round(c.duration * fps)) for c in movie.clips) / fps
        if any(c.join != "カット" for c in movie.clips[1:]):
            joined = join_parts(movie, root, progress, cancelled, preview)
            if joined:
                args = ["-i", str(joined)]
                long = probe(joined).length / 1000
        if movie.music:
            fade = min(MUSIC_FADE, long / 3)
            args += ["-stream_loop", "-1", "-i", str(Path(movie.music).resolve(strict=True)),
                     "-filter_complex", f"[1:a]volume={movie.level/100}{both_sides(movie.music)},afade=t=out:st={long-fade}:d={fade}[bg];[0:a][bg]amix=inputs=2:duration=first:normalize=0,alimiter=limit=0.95[mix]",
                     "-map", "0:v", "-map", "[mix]"]
        def check():
            if cancelled():
                raise InterruptedError("書き出しを中止しました。")
        def write(tmp):
            run_ffmpeg(args + ["-c:v", "copy", "-c:a", "aac", "-movflags", "+faststart", tmp], cancelled)
            require_decodable_video(tmp)
            check()
        # プレビューの保存先は作業用のフォルダーなので、「別の場所を選ぶ」とは案内しない。見終わったら消すので、別の場所にも残さない
        with saving() if preview else saving(destination):
            return save_video(destination, write, publish=publish_new_file, again=True, check=check, elsewhere=not preview)
