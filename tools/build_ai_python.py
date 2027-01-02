"""インストーラーに入れる、AI 用の Python の一式（dist/ai-python）を作り、動くことを確かめる。

利用者の PC で環境を組み立てると、回線・セキュリティーソフト・PC の設定のどれか 1 つで止まる。CPU で動く作成に
要る物は、ここで組み立て終えて配る。venv は作った場所の絶対パスを持ち、別の場所へ移すと動かないので、
場所を選ばない Python（python-build-standalone。「AI の準備」で uv が入れる物と同じ配布元）に、部品を直接入れる。

使い方:
  python tools/build_ai_python.py [作る場所]           作って、確かめる（省くと dist/ai-python）
  python tools/build_ai_python.py --check 一式の場所   インストールした先の一式を確かめる
Windows と Linux（どちらも x64）で、同じ手順で動く。torch の版と DLL の一覧は moviemaker/ai_parts.py から読む。
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from moviemaker import ai_parts, bundled_ai  # noqa: E402

WINDOWS = os.name == "nt"

# GPU 用の PyTorch は、この Python に読ませる。3.12 から上げるときは、ai_parts.PYTHON と、環境の名前（gpu_setup.ENV_NAME）も変える
# （前の Python 用の部品は、新しい Python では読めない）
PYTHON_VERSION, PYTHON_BUILD = "3.12.16", "20261215"
ARCHIVES = {  # 配布元の SHA256SUMS の値
    "win32": ("x86_64-pc-windows-msvc", "51ce1061f62891598a63d3adefd55d4e6381ac82f2d2dbc7fe352511789831da"),
    "linux": ("x86_64-unknown-linux-gnu", "482ab7e324d42b0701f9ae88a8a86e9591b84a9a89d69e91d760796474609aad"),
}
URL = "https://github.com/astral-sh/python-build-standalone/releases/download/{build}/{name}"
# 一式の中の相対パスの上限（文字）。既定の置き場（C:\Users\<利用者の名前>\AppData\Local\Programs\MovieMaker\ai-python）と、
# 更新の間だけ移す控えの名前（installer/moviemaker.iss の OldName と DoneName）を足しても、260 文字に届かせない。
# 利用者のフォルダーの名前は 40 文字、控えの名前は 9 文字まで見込む
LONGEST = 155
# 使わない標準の部品。窓は、アプリの側だけが出す。turtle は tkinter が無いと読めないが、小さいので残る
UNUSED_STDLIB = ("test", "idlelib", "turtledemo", "tkinter", "_tkinter")
WORKERS = ("generate_ai", "chat_worker", "story_worker", "drawing_worker", "wan_idle", "wan_a14b", "portrait", "key_motion",
           "reference_video", "ltx_video", "ltx_input", "lighting", "idle_review")

# requirements-ai.txt の部品を全部読み込み、それぞれに小さな仕事を 1 つさせる。モデルは取得しない
CHECK = r"""
import io, json, os, sys, tempfile
import numpy as np, torch, onnxruntime, sentencepiece, safetensors.torch, accelerate, huggingface_hub, ftfy, google.protobuf
import diffusers, transformers, pyopenjtalk
from PIL import Image
from diffusers import (AutoencoderKL, AutoencoderKLWan, LTXConditionPipeline, LTXImageToVideoPipeline, StableDiffusionImg2ImgPipeline,
                       StableDiffusionPipeline, UniPCMultistepScheduler, WanImageToVideoPipeline, WanPipeline, WanVACEPipeline)
from transformers import AutoModelForCausalLM, AutoTokenizer, Qwen3Config, UMT5EncoderModel
from google.protobuf import struct_pb2
place = os.path.realpath(sys.prefix)
for module in (torch, diffusers, transformers, onnxruntime, np, Image, accelerate, pyopenjtalk):
    assert os.path.realpath(module.__file__).startswith(place + os.sep), module.__file__
assert torch.version.cuda is None
torch.manual_seed(0)
x = torch.randn(64, 64)
assert torch.allclose(torch.linalg.inv(x) @ x, torch.eye(64), atol=1e-1)
assert torch.nn.functional.conv2d(torch.ones(1, 1, 8, 8), torch.ones(1, 1, 3, 3)).sum() == 36 * 9
with torch.inference_mode():
    vae = AutoencoderKL(block_out_channels=(32,), norm_num_groups=32)
    assert vae(torch.zeros(1, 3, 16, 16)).sample.shape == (1, 3, 16, 16)
    small = Qwen3Config(vocab_size=64, hidden_size=16, intermediate_size=32, num_hidden_layers=1, num_attention_heads=2,
                        num_key_value_heads=2, head_dim=8, pad_token_id=0, bos_token_id=None, eos_token_id=None)
    out = AutoModelForCausalLM.from_config(small).generate(torch.ones(1, 3, dtype=torch.long), max_new_tokens=2, do_sample=False)
    assert out.shape == (1, 5)
data = safetensors.torch.load(safetensors.torch.save({"a": torch.ones(2)}))
assert float(data["a"].sum()) == 2
picture = io.BytesIO(); Image.new("RGB", (8, 8), "red").save(picture, "PNG")
assert Image.open(io.BytesIO(picture.getvalue())).getpixel((0, 0)) == (255, 0, 0)
assert ftfy.fix_text("\u00c3\u00a9") == "\u00e9"
assert struct_pb2.Value.FromString(struct_pb2.Value(number_value=3).SerializeToString()).number_value == 3
voice, rate = pyopenjtalk.tts("\u3053\u3093\u306b\u3061\u306f")
assert rate > 0 and len(voice) > 1000 and np.abs(voice).max() > 0
with tempfile.TemporaryDirectory() as folder:
    # ここで学ばせた分け方で、読み戻す
    model = io.BytesIO()
    sentencepiece.SentencePieceTrainer.train(sentence_iterator=iter(["hello world", "hello there", "world of words"] * 20),
                                             model_writer=model, vocab_size=20, hard_vocab_limit=False, minloglevel=2)
    pieces = sentencepiece.SentencePieceProcessor(model_proto=model.getvalue())
    assert pieces.decode(pieces.encode("hello world")) == "hello world"
# y = x + x だけの、ONNX の最小のモデル
node = b"\x0a\x01x\x0a\x01x\x12\x01y\x22\x03Add"
def value(name): return b"\x0a\x01" + name + b"\x12\x0a\x0a\x08\x08\x01\x12\x04\x0a\x02\x08\x02"
def field(tag, body): return bytes([tag, len(body)]) + body
graph = field(0x0a, node) + b"\x12\x01g" + field(0x5a, value(b"x")) + field(0x62, value(b"y"))
onnx = b"\x08\x08" + field(0x3a, graph) + field(0x42, b"\x0a\x00\x10\x0d")
session = onnxruntime.InferenceSession(onnx, providers=["CPUExecutionProvider"])
assert session.run(None, {"x": np.array([1, 2], np.float32)})[0].tolist() == [2, 4]
"""
# 渡した名前のうち、読み込めた標準の部品を書き出す。C の部品が使う DLL の欠けは、ファイルの一覧では分からない
STDLIB_CHECK = """
import contextlib, importlib, io, json, sys
found = []
for name in json.loads(sys.argv[1]):
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            importlib.import_module(name)
    except Exception:
        continue
    found.append(name)
print(json.dumps(found))
"""
CHECK += """
sys.path.insert(0, sys.argv[1])
import importlib
for name in sys.argv[2].split(","):
    importlib.import_module(name)
print("CHECK OK", sys.version.split()[0], "torch", torch.__version__)
"""


def size_of(folder):
    """（ファイルの大きさの合計, ファイルの数）。リンクは数えない。"""
    files = [path for path in Path(folder).rglob("*") if path.is_file() and not path.is_symlink()]
    return sum(path.stat().st_size for path in files), len(files)


def say(name, folder):
    size, count = size_of(folder)
    print(f"{name}: {size / 1e6:,.0f} MB、{count:,} ファイル", flush=True)


def run(command, **settings):
    """この PC の Python と pip の設定を持ち込まずに動かす。アプリが準備のコマンドを動かすときと同じにする。"""
    env = {**ai_parts.isolated_env(dict(os.environ)), **settings}
    return subprocess.run([str(part) for part in command], check=True, env=env)


def fetch_python(cache):
    """専用の Python の配布物を取得し、配布元の印（SHA-256）と比べる。"""
    target, digest = ARCHIVES[sys.platform]
    name = f"cpython-{PYTHON_VERSION}+{PYTHON_BUILD}-{target}-install_only_stripped.tar.gz"
    archive = Path(cache) / name
    for wait in (5, 20, None):
        if not archive.is_file():
            part = archive.with_suffix(".part")
            try:
                url = URL.format(build=PYTHON_BUILD, name=name.replace("+", "%2B"))
                with urllib.request.urlopen(url, timeout=60) as reply, part.open("wb") as out:
                    shutil.copyfileobj(reply, out)
                part.replace(archive)
            except OSError as error:
                if wait is None:
                    raise
                print(f"Python を取得できませんでした: {error}。{wait} 秒待って、もう一度試します。", flush=True)
                time.sleep(wait)
                continue
        if hashlib.sha256(archive.read_bytes()).hexdigest() == digest:
            return archive
        archive.unlink()
    raise SystemExit("取得した Python が、配布元の印と合いません。")


def site_packages(place):
    return place / "Lib" / "site-packages" if WINDOWS else place / "lib" / "python3.12" / "site-packages"


def install(place):
    """部品を入れる。版は、「AI の準備」の CPU 用と同じ。"""
    python = bundled_ai.python_in(place)
    stdlib = site_packages(place).parent
    (stdlib / "EXTERNALLY-MANAGED").unlink(missing_ok=True)
    pip = [python, *ai_parts.PIP, "--no-compile"]
    run([*pip, *ai_parts.CPU_TORCH])
    run([*pip, "-r", ROOT / "requirements-ai.txt"])
    if WINDOWS:
        # Windows は、python.exe の隣から DLL を探す。Visual C++ の入っていない PC でも、部品を読み込めるようにする
        for name in ai_parts.RUNTIME_DLLS:
            shutil.copyfile(place / "Scripts" / name, place / name)


def modules(place):
    """一式の中の、読み込める部品の名前（json、json.decoder、torch.nn など）。動かさずに、ファイルの一覧から出す。"""
    site, stdlib = site_packages(place), site_packages(place).parent
    found = set()
    for path in place.rglob("*"):
        if path.suffix.lower() not in (".py", ".pyd", ".so"):
            continue
        for base in (site, stdlib / "lib-dynload", stdlib, place / "DLLs"):
            if path.is_relative_to(base):
                parts = [*path.relative_to(base).parts[:-1], path.name.split(".")[0]]
                if all(part.isidentifier() for part in parts):  # torch-2.8.0.dist-info などは、部品ではない
                    found.add(".".join(parts[:-1] if parts[-1] == "__init__" else parts))
                break
    return found


def lost(before, after):
    """外したことで無くなった部品のうち、使わないと決めた物でない物。"""
    return sorted(name for name in before - after
                  if name.split(".")[0] not in UNUSED_STDLIB and "tests" not in name.split(".")
                  and not name.startswith("torch.include."))


def importable(place, names=None):
    """標準の部品のうち、一式の Python が実際に読み込める物の名前。names を省くと、使わない物を除いた全部で試す。"""
    if names is None:
        # antigravity はブラウザーを開く。turtle は、外す tkinter を使う
        names = sorted(sys.stdlib_module_names - {*UNUSED_STDLIB, "antigravity", "turtle"})
    done = subprocess.run([str(bundled_ai.python_in(place)), "-W", "ignore", "-c", STDLIB_CHECK, json.dumps(names)], check=True,
                          stdout=subprocess.PIPE, encoding="utf-8", env=ai_parts.isolated_env(dict(os.environ)))
    return json.loads(done.stdout)


def trim(place):
    """動かすのに使わない物を外す。

    外し過ぎは、build が、外す前と後の部品の名前を比べて見つける。Windows のファイルの名前は大文字と小文字を
    区別しないので、同じ指定でも当たる物が変わる（lib/thread* は、Linux では Tcl の部品、Windows では threading.py）。
    そのため、OS ごとの置き場の物は分けて書き、照合も、書いたとおりの大文字と小文字で行う。
    """
    site, stdlib = site_packages(place), site_packages(place).parent

    def match(folder, *patterns):
        return [path for pattern in patterns for path in folder.glob(pattern, case_sensitive=True)]
    gone = [site / "torch" / "include",                  # C++ の部品を作るための物
            site / "torch" / "share",
            *match(site / "torch" / "lib", "*.lib"),
            *match(site / "torch" / "bin", "protoc*", "*test*"),
            *(stdlib / name for name in UNUSED_STDLIB),
            place / "include", place / "share",
            *match(site, "*/tests", "sympy/*/tests", "sympy/*/*/tests", "**/*.pyi", "**/*.pdb")]
    if WINDOWS:
        gone += [place / "tcl", place / "libs", place / "Scripts",  # Scripts の起動用の exe は、作った場所の絶対パスを持つ
                 *match(place / "DLLs", "tcl*", "tk*", "_tkinter*")]
    else:
        gone += [*match(place / "lib", "tcl*", "tk*", "itcl*", "thread*"),
                 *match(stdlib, "lib-dynload/_tkinter*", "config-3.12*"),
                 *(path for path in (place / "bin").iterdir() if path.name != "python3.12")]
    for path in gone:
        if path.is_dir() and not path.is_symlink():
            shutil.rmtree(path)
        else:
            path.unlink(missing_ok=True)


def dated_caches(place):
    """元のファイルの時刻と比べる形の .pyc。5〜8 バイト目が、比べ方の印（1 は、比べない）。"""
    def way(path):
        with path.open("rb") as file:
            return file.read(8)[4:]
    return [path for path in sorted(place.rglob("*.pyc")) if way(path) != b"\1\0\0\0"]


def compile_all(place):
    """.pyc を先に作る。無いと、入れてから初めて使うときと、全員用に入れて書けない所（Program Files）にあるときに、数千の部品を読み直して遅くなる。

    インストーラーはファイルの時刻を丸める。時刻で古さを決める .pyc だと、丸めた物が全部使われなくなるので、
    元のファイルと比べない形（unchecked-hash）にする。部品を入れるときに Python が書いた、時刻で決める .pyc は、先に消す。
    Windows では、ほかの処理が読んでいるファイルを置き換えられない。並べて動く処理は、起動するときに標準の部品の .pyc を読むので、
    残したまま作り直すと、取り合いになった物だけが、知らせも無く古い形のまま残る。
    """
    for path in place.rglob("__pycache__/*.pyc"):
        path.unlink()
    subprocess.run([str(bundled_ai.python_in(place)), "-m", "compileall", "-q", "-f", "-j", "0", "-s", str(place),
                    "--invalidation-mode", "unchecked-hash", str(site_packages(place).parent)],
                   # 並べて動く処理は、起動するときに読んだ標準の部品の .pyc も、時刻で決める形で書く。作り直した物を上書きさせない
                   env={**ai_parts.isolated_env(dict(os.environ)), "PYTHONDONTWRITEBYTECODE": "1"},
                   # 見本のための、文法の誤ったファイルを持つ部品があるので、終了コードは見ない
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    if not any((site_packages(place) / "torch" / "__pycache__").glob("__init__.*.pyc")):
        raise SystemExit(".pyc を作れませんでした。")
    if dated := dated_caches(place):
        raise SystemExit(f"時刻で古さを決める .pyc が残っています: {'、'.join(map(str, dated[:5]))}")


def write_manifest(place, names):
    """アプリが、動かさずに欠けを見つけるための印。起動のたびに見るので、消されやすい物と、入り口になる物だけを並べる。

    全部のファイルの中身の印は、作成が失敗したときにだけ使うので、別のファイルに分ける。names は、読み込める標準の部品。
    """
    digests = {path.relative_to(place).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
               for path in sorted(place.rglob("*")) if path.is_file()}
    (place / bundled_ai.DIGESTS).write_text(json.dumps(digests, ensure_ascii=False, indent=0), encoding="utf-8")
    site = site_packages(place)
    files = [path for path in place.rglob("*")
             if path.suffix.lower() in (".exe", ".dll", ".pyd", ".so") or ".so." in path.name]
    files += [*site.glob("*/__init__.py"), site.parent / "os.py", place / bundled_ai.DIGESTS, bundled_ai.python_in(place)]
    listed = {path.relative_to(place).as_posix(): path.stat().st_size for path in sorted(set(files)) if path.is_file()}
    about = {"python": PYTHON_VERSION, "torch": ai_parts.CPU_TORCH[0],
             "requirements": bundled_ai.requirements_mark(ROOT / "requirements-ai.txt"), "files": listed, "modules": names}
    (place / bundled_ai.MANIFEST).write_text(json.dumps(about, ensure_ascii=False, indent=0), encoding="utf-8")
    print(f"印を付けたファイル: {len(listed)}", flush=True)


def check(place, workers=ROOT / "moviemaker"):
    """一式を、アプリが見る物と、動かす物の両方で確かめる。"""
    place = Path(place).resolve()
    began = time.perf_counter()
    reason = bundled_ai.problem(place, ROOT / "requirements-ai.txt")
    print(f"アプリの見分けにかかった時間: {(time.perf_counter() - began) * 1000:.0f} ミリ秒", flush=True)
    if reason:
        raise SystemExit(f"アプリが、この一式を使いません: {reason}")
    longest = max((path.relative_to(place).as_posix() for path in place.rglob("*")), key=len)
    print(f"いちばん長い相対パス: {len(longest)} 文字", flush=True)
    if len(longest) > LONGEST:
        raise SystemExit(f"パスが長すぎて、入れられない PC があります: {longest}")
    if changed := bundled_ai.damage(place):
        raise SystemExit(f"作ったときと、中身が違います: {changed}")
    print(f"全部のファイルの中身を比べた時間: {time.perf_counter() - began:.0f} 秒", flush=True)
    python = bundled_ai.python_in(place)
    print(f"Python: {python}", flush=True)
    names = json.loads((place / bundled_ai.MANIFEST).read_text(encoding="utf-8"))["modules"]
    if unread := sorted(set(names) - set(importable(place, names))):
        raise SystemExit(f"標準の部品を読み込めません: {'、'.join(unread)}")
    print(f"読み込めた標準の部品: {len(names)}", flush=True)
    began = time.perf_counter()
    run([python, "-c", ai_parts.CPU_CHECK])  # アプリが、壊れを確かめるときに使う物
    print(f"アプリの確認にかかった時間: {time.perf_counter() - began:.0f} 秒", flush=True)
    run([python, "-c", CHECK, workers, ",".join(WORKERS)])
    if WINDOWS:
        from tools.ai_setup_check import check_runtime
        check_runtime(str(python), place)
    with tempfile.TemporaryDirectory(prefix="moviemaker-venv ") as folder:
        # GPU 用の準備は、この一式に PyTorch だけを足す。確認用の PC に GPU は無いので、CPU 版を同じ入れ方で入れて、
        # 一式には書き込まずに入り、足した物のほうが読まれるかを見る
        beside = Path(folder) / "山田 太郎" / bundled_ai.GPU_FOLDER
        work = beside.parent / "tmp"
        work.mkdir(parents=True)
        run(ai_parts.beside_command(python, beside, ai_parts.CPU_TORCH), TEMP=str(work), TMP=str(work), TMPDIR=str(work))
        run([python, "-c", ai_parts.CPU_CHECK + "; import os, sys; "
             "assert os.path.samefile(os.path.dirname(os.path.dirname(torch.__file__)), sys.argv[1]), torch.__file__; "
             "print('BESIDE OK', torch.__version__)", beside], PYTHONPATH=str(beside))
        # 前の版の準備で作った CPU 用の環境は、この Python につなぎ直す。取得をせずに、pip まで動く環境になるか
        env = Path(folder) / "山田 太郎" / "cpu"
        run([python, "-m", "venv", env], PIP_NO_INDEX="1")
        run([env / ("Scripts/python.exe" if WINDOWS else "bin/python"), "-m", "pip", "--version"])
    print("OK", flush=True)


def build(place, cache):
    if place.exists():
        shutil.rmtree(place)
    place.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=place.parent) as folder:
        with tarfile.open(fetch_python(cache)) as archive:
            archive.extractall(folder, filter="data")
        work = Path(folder) / "python"
        install(work)
        say("外す前", work)
        before, names = modules(work), importable(work)
        trim(work)
        say("外したあと", work)
        # 外す物の指定が、要る物まで巻き込んでいないか。名前の大文字と小文字の扱いは OS で違うので、作るたびに比べる
        if gone := lost(before, modules(work)):
            raise SystemExit(f"要る部品まで外しました: {'、'.join(gone[:20])}")
        compile_all(work)
        write_manifest(work, names)
        # 作った場所と違う場所で動くことを、配る前に確かめる
        shutil.move(work, place)
    say(".pyc を足したあと", place)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("place", nargs="?", type=Path, default=ROOT / "dist" / "ai-python")
    parser.add_argument("--check", action="store_true", help="作らずに、place の一式を確かめるだけにする")
    parser.add_argument("--cache", type=Path, help="取得した Python の配布物を置く場所")
    options = parser.parse_args()
    if not options.check:
        with tempfile.TemporaryDirectory() as folder:
            if options.cache:
                options.cache.mkdir(parents=True, exist_ok=True)
            build(options.place.resolve(), options.cache or Path(folder))
    check(options.place)


if __name__ == "__main__":
    main()
