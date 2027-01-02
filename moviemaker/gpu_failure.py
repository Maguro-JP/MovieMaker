"""AI 作画に失敗した GPU を覚え、同じ状態の間は、始めから CPU で作画できるようにする。

覚えておかないと、GPU で動かない PC は、作成のたびに失敗を待ってから CPU で描き直すことになる。
GPU、ドライバーの版、AI 用の環境のどれかが変わると、失敗の原因も変わったかもしれないので、もう一度 GPU から試す。
ゲームなどが GPU のメモリーを使っていただけのこともあるので、失敗したときより空きが増えたときも、もう一度試す。
"""
import json
import shutil
import subprocess

from . import debuglog, pc_memory, video_preflight

NAME = "gpu-failed.json"
MORE_FREE = 500  # MiB。これだけ空きが増えたら、ほかのアプリが GPU を放したと見る。画面の描画だけの増減では試し直さない


def _ask(what):
    """GPU に聞いた答えの行。答えをもらえなければ空。"""
    tool = video_preflight._driver_tool() or shutil.which("nvidia-smi")
    if not tool:
        return []
    try:
        done = subprocess.run([tool, f"--query-gpu={what}", "--format=csv,noheader,nounits"], capture_output=True, text=True,
                              errors="replace", timeout=5, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except (OSError, subprocess.SubprocessError):
        return []
    return done.stdout.strip().splitlines() if done.returncode == 0 else []


def installed():
    """いまの GPU の名前とドライバーの版。答えをもらえなければ空。"""
    return "\n".join(_ask("name,driver_version"))


def free_memory():
    """GPU の空きメモリー（MiB）。GPU が複数あれば合計。分からなければ None。"""
    try:
        return sum(int(line) for line in _ask("memory.free")) or None
    except ValueError:
        return None  # メモリーの量を答えない GPU は「[N/A]」を返す


def look():
    """失敗した直後の GPU の様子。CPU での描き直しには何分もかかり、その間にほかのアプリが閉じられるので、描き直す前に見る。"""
    return {"gpu": installed(), "free": free_memory()}


def known(python, work=""):
    """この環境と、いまの GPU と、絵を描くモデル work の組み合わせが、前に失敗しているか。GPU に聞くのは、失敗を覚えているときだけ。"""
    found = pc_memory.read(NAME)
    if not found or found.get("environment") != pc_memory.environment(python) or found.get("work", "") != work:
        return False
    now = installed()
    if now and now != found.get("gpu"):
        return False
    before, free = found.get("free"), free_memory()
    return not (isinstance(before, int) and free is not None and free >= before + MORE_FREE)


def remember(python, seen, work=""):
    """失敗を覚える。seen は、失敗した直後の look()。work は、絵を描くモデル。

    GPU の様子か、環境が変わったことが分からない PC では、直ったことにも気付けないので、アプリを閉じるまでだけ覚える。"""
    found = {"environment": pc_memory.environment(python), "work": work, **seen}
    debuglog.write("この GPU では作画できなかったため、次から CPU で作画します", json.dumps(found, ensure_ascii=False))
    pc_memory.write(NAME, found, lasting=bool(seen["gpu"]) and seen["free"] is not None and bool(found["environment"][1]))


def forget():
    pc_memory.forget(NAME)
