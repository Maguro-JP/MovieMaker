"""Install verified local wheels into a unique Dev slot; publish after readiness."""
from pathlib import Path
import json, os, re, shutil, subprocess, tempfile
from hunyuan15_external import run_external
from uuid import uuid4
from hunyuan15_slot_space import preflight_slot
from hunyuan15_runtime_admission import check_python

def install_verified(root, base_python, wheelhouse, lock, *, probe=check_python, disk_usage=shutil.disk_usage, inspect_imports=None):
    root, base_python, wheelhouse = map(Path,(root,base_python,wheelhouse))
    if not base_python.is_absolute() or not base_python.is_file() or not lock:
        raise ValueError("有効な専用Pythonと固定済み一覧が必要です。")
    names = []
    wheels = []
    for name, sha in sorted(lock.items()):
        if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.+!-]{1,240}\.whl", name) or not re.fullmatch(r"[a-f0-9]{64}", sha):
            raise ValueError("固定済み一覧が不正です。")
        wheel = wheelhouse / name
        if not wheel.is_file() or wheel.is_symlink():
            raise ValueError(f"パッケージが見つかりません: {name}")
        wheels.append(wheel)
        names.append(f"{wheel.absolute().as_uri()} --hash=sha256:{sha}")
    slots = root / "slots"
    preflight_slot(slots, wheels, disk_usage=disk_usage)
    slots.mkdir(parents=True,exist_ok=True)
    sid = uuid4().hex
    slot = (slots / sid).absolute()
    env = {k:v for k,v in os.environ.items()
           if not k.upper().startswith(("PYTHON","PIP_"))}
    def run(*cmd):
        p = run_external([str(x) for x in cmd], env=env,
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                           text=True, errors="replace", timeout=600)
        if p.returncode:
            raise RuntimeError("専用環境の準備に失敗しました。既存環境は変更していません。")
    # Use the same volume measured by preflight for pip temporary files.
    tmpdir = slot / "tmp"
    published = False
    staging = None
    try:
        tmpdir.mkdir(parents=True)
        env.update({k:str(tmpdir) for k in ("TMP", "TEMP", "TMPDIR")})
        run(base_python,"-I","-m","venv",slot)
        exe = slot / ("Scripts/python.exe" if os.name=="nt" else "bin/python")
        req = slot / "app-wheel-lock.txt"
        req.write_text("\n".join(names)+"\n",encoding="utf-8")
        run(exe,"-I","-m","pip","--disable-pip-version-check","--isolated",
            "install","--no-index","--no-deps","--require-hashes","--only-binary=:all:",
            "--no-cache-dir","-r",req)
        run(exe,"-I","-m","pip","--disable-pip-version-check","--isolated","check")
        shutil.rmtree(tmpdir)
        if inspect_imports is not None:
            passed = inspect_imports(exe, slot) is True
            return {"ready":False, "imports_verified":passed}
        result = probe(exe)
        if not isinstance(result,dict) or result.get("ready") is not True:
            return {"ready":False,"reason":result.get("reason","起動条件を満たしていません。") if isinstance(result,dict) else "起動確認の応答が不正です。"}
        fd, tmp = tempfile.mkstemp(dir=root,prefix=".hunyuan15-active-")
        staging=Path(tmp)
        with os.fdopen(fd,"w",encoding="utf-8") as f:
            json.dump({"slot":sid},f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(staging,root/"hunyuan15-active.json")
        published=True
        return {"ready":True}
    finally:
        if staging is not None:
            staging.unlink(missing_ok=True)
        if not published:
            shutil.rmtree(slot,ignore_errors=True)
