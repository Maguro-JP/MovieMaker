"""Run the dedicated readiness worker without loading heavy libraries into Qt."""
from pathlib import Path
import os, json, re, subprocess, sys
from hunyuan15_external import run_external

CHECK = "hunyuan15-runtime-v1"
MODES = {"text","image"}

def selected_python(root):
    root=Path(root).absolute()
    doc=root/"hunyuan15-active.json"
    try:
        if doc.stat().st_size>4096:
            return None
        rec=json.loads(doc.read_text(encoding="utf-8"))
        key=rec.get("slot") if isinstance(rec,dict) else None
        if not isinstance(key,str) or not re.fullmatch(r"[a-f0-9]{32}",key):
            return None
        parent=(root/"slots").resolve(strict=True)
        slot=parent/key
        if slot.is_symlink() or not (slot/"pyvenv.cfg").is_file():
            return None
        exe=slot/("Scripts/python.exe" if os.name=="nt" else "bin/python")
        # Venv executable links may target the base interpreter: run via the
        # venv path, not the resolved target, to keep sys.prefix.
        return exe if exe.is_file() else None
    except (OSError, ValueError):
        return None

def bundled_worker():
    return Path(getattr(sys,"_MEIPASS",Path(__file__).resolve().parent))/"hunyuan15_runtime_probe.py"

def child_env():
    env={k:v for k,v in os.environ.items() if not k.upper().startswith("PYTHON")}
    env.update(HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",HF_DATASETS_OFFLINE="1",PYTHONNOUSERSITE="1")
    if hasattr(sys,"_MEIPASS") and sys.platform.startswith("linux"):
        if "LD_LIBRARY_PATH_ORIG" in env:
            env["LD_LIBRARY_PATH"]=env.pop("LD_LIBRARY_PATH_ORIG")
        else:
            env.pop("LD_LIBRARY_PATH",None)
    return env

def check_python(exe, *, worker=None, timeout=120):
    exe=Path(exe)
    script=Path(worker) if worker is not None else bundled_worker()
    fail=lambda why: {"ready":False,"reason":why}
    if not exe.is_absolute() or not exe.is_file() or not script.is_absolute() or not script.is_file():
        return fail("専用Pythonまたは起動確認プログラムが見つかりません。")
    env=child_env()
    flags = getattr(subprocess,"CREATE_NO_WINDOW",0)
    try:
        res=run_external([str(exe),"-I","-B",str(script)],cwd=script.parent,
                           env=env,capture_output=True,timeout=timeout,creationflags=flags)
        if len(res.stdout)>64*1024:
            raise ValueError("oversized")
        lines=res.stdout.decode("utf-8").splitlines()
        data=json.loads(lines[-1]) if lines else {}
        if not isinstance(data,dict) or data.get("check")!=CHECK:
            raise ValueError("protocol")
        modes=data.get("modes")
        if (res.returncode==0 and data.get("ready") is True and
                isinstance(modes,list) and len(modes)==2 and all(isinstance(k,str) for k in modes)
                and set(modes)==MODES):
            return {"ready":True}
        return fail(str(data.get("reason") or "文章・画像の両方の起動確認が必要です。")[:350])
    except subprocess.TimeoutExpired:
        return fail("専用環境の起動確認が時間切れになりました。")
    except (OSError, ValueError):
        return fail("専用環境の起動確認結果を読めません。")
