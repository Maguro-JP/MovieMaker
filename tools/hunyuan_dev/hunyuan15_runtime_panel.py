"""Dev-only runtime entry. Regular MovieMaker does not import this module."""
from pathlib import Path
import argparse, json, os, subprocess, sys
from hunyuan15_external import run_external
from PySide6.QtCore import QThread, Signal, Qt
from PySide6.QtWidgets import QApplication, QDialog, QLabel, QPushButton, QVBoxLayout
from hunyuan15_dev_setup_dialog import setup_dialog
from hunyuan15_runtime_dialog import RuntimeDialog
from hunyuan15_runtime_admission import selected_python, check_python
from hunyuan15_staged_runtime import install_verified
from hunyuan15_cp314_abi import verify_python_abi
from hunyuan15_cp314_profile import profile_root, wheel_manifest
from hunyuan15_cp314_stage import install_gpu_cached_wheels, probe_gpu
from hunyuan15_render_dialog import render_dialog
from hunyuan15_models_dialog import ModelsDialog
from hunyuan15_media_pair import media_pair, check_media_pair
from hunyuan15_windows_paths import default_windows_root, pythoncore_paths, choose_python


class CheckJob(QThread):
    ready = Signal(bool, str)
    def __init__(self, owner, root, check):
        super().__init__(owner)
        self.root,self.check=root,check
    def run(self):
        try:
            exe=selected_python(self.root)
            result=self.check(exe) if exe else {"ready":False,"reason":"専用環境は未設定です。"}
            self.ready.emit(result.get("ready") is True, str(result.get("reason","")))
        except Exception:
            self.ready.emit(False,"専用環境の状態を確認できませんでした。")


class SetupCheck(QThread):
    def __init__(self, owner, discover):
        super().__init__(owner)
        self.discover, self.path = discover, None
    def run(self):
        try:
            self.path=self.discover()
        except (OSError, ValueError):
            pass


class RuntimePanel(QDialog):
    def __init__(self, root, factory, *, check=check_python, make_render=None, make_models=ModelsDialog, discover=None, python_override=False, cp314=False):
        super().__init__()
        self.root,self.factory,self.check=root,factory,check
        self.job=None
        self.discover=discover
        self.python_override=python_override
        self.cp314=cp314
        self.python_version="3.14" if cp314 else "3.12"
        self.child=None
        self.make_render=make_render
        self.make_models=make_models
        self.runtime_ready=False
        self.setWindowTitle("MovieMaker Dev | HunyuanVideo 1.5" + (" | Python 3.14 (実験用)" if cp314 else ""))
        self.state=QLabel("専用環境の状態は未確認です。")
        self.state.setWordWrap(True)
        self.state.setTextFormat(Qt.TextFormat.PlainText)
        self.state.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse |
                                           Qt.TextInteractionFlag.TextSelectableByKeyboard)
        self.status_button=QPushButton("起動条件を確認")
        self.setup_button=QPushButton("準備画面を開く")
        self.setup_button.setEnabled(factory is not None)
        self.models_button=QPushButton("モデル管理を開く")
        self.render_button=QPushButton("動画生成を開く")
        self.render_button.setEnabled(False)
        layout=QVBoxLayout(self)
        for w in (self.state,self.status_button,self.setup_button,self.models_button,self.render_button): layout.addWidget(w)
        if factory is None:
            layout.addWidget(QLabel(f"Windows x64と専用のPython {self.python_version}が必要です。"))
        self.status_button.clicked.connect(self.start_check)
        self.setup_button.clicked.connect(self.open_setup)
        self.models_button.clicked.connect(self.open_models)
        self.render_button.clicked.connect(self.open_render)

    def start_check(self):
        if self.job is not None or self.child is not None: return
        self.render_button.setEnabled(False)
        self.status_button.setEnabled(False)
        self.setup_button.setEnabled(False)
        self.models_button.setEnabled(False)
        self.state.setText("文章・画像の起動条件を確認しています。")
        self.job=CheckJob(self,self.root,self.check)
        self.job.ready.connect(self.show_result)
        self.job.finished.connect(self.check_finished)
        self.job.start()

    def show_result(self,ok,why):
        self.runtime_ready=ok
        self.state.setText("文章・画像用ランタイムの起動条件を満たしています。"
                           if ok else why or "専用環境を利用できません。")

    def check_finished(self):
        job,self.job=self.job,None
        job.deleteLater()
        self.status_button.setEnabled(True)
        self.setup_button.setEnabled(self.factory is not None)
        self.models_button.setEnabled(True)
        self.render_button.setEnabled(self.runtime_ready and self.make_render is not None)

    def open_models(self):
        if self.job is not None or self.child is not None: return
        self.child=self.make_models(self.root,self)
        self.child.finished.connect(self.models_finished)
        for button in (self.render_button,self.status_button,self.setup_button,self.models_button):
            button.setEnabled(False)
        self.child.open()

    def models_finished(self,_):
        child,self.child=self.child,None
        child.deleteLater()
        self.status_button.setEnabled(True)
        self.setup_button.setEnabled(self.factory is not None)
        self.models_button.setEnabled(True)
        self.render_button.setEnabled(self.runtime_ready and self.make_render is not None)

    def open_render(self):
        if not self.runtime_ready or self.make_render is None or self.job is not None or self.child is not None: return
        self.child=self.make_render(self)
        self.child.finished.connect(self.setup_finished)
        for button in (self.render_button,self.status_button,self.setup_button,self.models_button): button.setEnabled(False)
        self.child.open()

    def open_setup(self):
        if self.factory is None or self.job is not None or self.child is not None: return
        if self.discover is None:
            self.show_setup(self.factory(self))
            return
        for button in (self.status_button,self.setup_button,self.models_button,self.render_button):
            button.setEnabled(False)
        self.state.setText(f"Python {self.python_version} x64 の起動条件を確認しています。")
        self.job=SetupCheck(self,self.discover)
        self.job.finished.connect(self.discovery_finished)
        self.job.start()

    def discovery_finished(self):
        job,self.job=self.job,None
        base=job.path
        job.deleteLater()
        if base is None:
            version = self.python_version
            guidance = (f"Python {version} x64 が見つからないか、起動できません。\n"
                        f"Windows向け公式ガイド: https://docs.python.org/{version}/using/windows.html\n"
                        f"Python {version} (64-bit) を準備したあと、もう一度「準備画面を開く」を押してください。")
            if self.cp314:
                guidance += "\n実験用モードでは --python に 3.14 x64 の絶対パスを指定します。3.12には切り替えません。"
            if self.python_override:
                guidance += "\n起動時の --python は、パスを修正するか、指定せずに開き直してください。"
            self.state.setText(guidance)
            self.status_button.setEnabled(True)
            self.setup_button.setEnabled(True)
            self.models_button.setEnabled(True)
            self.render_button.setEnabled(self.runtime_ready and self.make_render is not None)
            return
        try:
            dialog=self.factory(self,base)
        except (OSError,ValueError):
            self.state.setText("専用環境の保存先または設定を利用できません。")
            self.status_button.setEnabled(True)
            self.setup_button.setEnabled(True)
            self.models_button.setEnabled(True)
            self.render_button.setEnabled(self.runtime_ready and self.make_render is not None)
            return
        self.show_setup(dialog)

    def show_setup(self, dialog):
        self.child=dialog
        self.child.finished.connect(self.setup_finished)
        for button in (self.status_button,self.setup_button,self.models_button,self.render_button):
            button.setEnabled(False)
        self.child.open()

    def setup_finished(self,_):
        child,self.child=self.child,None
        child.deleteLater()
        self.start_check()

    def reject(self):
        if self.job is None and self.child is None: super().reject()

    def closeEvent(self,event):
        if self.job is not None or self.child is not None: event.ignore()
        else: super().closeEvent(event)


def eligible_windows_python(exe):
    if os.name!="nt" or exe is None or not exe.is_file(): return False
    try:
        code="import platform,struct,sys; print(int(sys.implementation.name=='cpython' and sys.version_info[:2]==(3,12) and platform.machine().lower() in ('amd64','x86_64') and struct.calcsize('P')==8))"
        env={k:v for k,v in os.environ.items() if not k.upper().startswith("PYTHON")}
        r=run_external([str(exe),"-I","-B","-c",code],env=env,
                         capture_output=True,timeout=10,creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
        return r.returncode==0 and r.stdout.strip()==b"1"
    except (OSError,subprocess.TimeoutExpired):
        return False


def discover_explicit_cp314(override):
    if override is None:
        return None
    # The selected version is explicit; neither registry discovery nor fallback.
    verify_python_abi(override, launch=run_external)
    return override


def discover_windows_python(override):
    import winreg
    return choose_python(override,pythoncore_paths(winreg),eligible_windows_python)


def check_cp314_setup_screen(panel):
    """Open the real setup screen, then close without downloading or installing."""
    from PySide6.QtTest import QTest

    def require(condition, why):
        if not condition:
            raise RuntimeError(why)

    require(panel.cp314 and panel.python_override and not panel.root.exists(),
            "CP314 setup smoke requires a selected interpreter and a fresh root")
    attempts = []

    def refuse(*args, **kwargs):
        attempts.append(True)
        raise RuntimeError("Acquisition and installation are forbidden in this smoke")

    factory = panel.factory

    def safe_factory(parent, base):
        dialog = factory(parent, base)
        dialog._fetch = dialog._install = refuse
        return dialog

    panel.factory = safe_factory
    QTest.mouseClick(panel.setup_button, Qt.MouseButton.LeftButton)
    for _ in range(300):
        if panel.job is None:
            break
        QTest.qWait(50)
    dialog = panel.child
    require(isinstance(dialog, RuntimeDialog) and QTest.qWaitForWindowExposed(dialog, 5000)
            and not dialog.grab().isNull(), "CP314 setup screen was not painted")
    require("2.95 GB" in dialog.info.text() and "まだ取得を開始していません。" == dialog.status.text()
            and dialog.start_button.isEnabled() and not dialog.cancel_button.isEnabled()
            and dialog.job is None and not attempts and not panel.root.exists(),
            "CP314 capacity or explicit download action is missing")
    require(not panel.render_button.isEnabled(), "Uninstalled CP314 must not allow generation")
    QTest.mouseClick(dialog.close_button, Qt.MouseButton.LeftButton)
    for _ in range(100):
        if panel.job is None:
            break
        QTest.qWait(50)
    require(panel.job is None and panel.child is None and panel.setup_button.isEnabled()
            and not panel.root.exists() and not panel.render_button.isEnabled() and not attempts,
            "Closing without downloading must leave setup untouched")
    return {"schema":"hunyuan15-windows-cp314-setup-ui-v1","profile":"cp314","capacity_gb":"2.95",
            "downloaded":False,"gpu_tested":False,"ok":True}


def check_windows_ui(panel, app, *, missing_python=False, cp314_setup=False):
    """Verify the installed Dev UI without fetching, accepting terms or rendering."""
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest

    def require(condition, why):
        if not condition:
            raise RuntimeError(why)

    require(os.name == "nt" and getattr(sys, "frozen", False) and
            app.platformName() == "windows", "Native frozen Windows Qt is required")
    require(QTest.qWaitForWindowExposed(panel, 5000), "Dev panel is not exposed")
    require(not panel.grab().isNull(), "Dev panel did not paint")
    if cp314_setup:
        report = check_cp314_setup_screen(panel)
        panel.close()
        print(json.dumps(report))
        return 0
    if missing_python:
        QTest.mouseClick(panel.setup_button, Qt.MouseButton.LeftButton)
        for _ in range(100):
            if panel.job is None:
                break
            QTest.qWait(50)
        require(panel.job is None and panel.child is None and not panel.runtime_ready and
                not panel.render_button.isEnabled() and panel.setup_button.isEnabled() and
                panel.models_button.isEnabled(), "Missing Python must keep generation disabled")
        guidance = panel.state.text()
        require(f"https://docs.python.org/{panel.python_version}/using/windows.html" in guidance and panel.python_version in guidance and
                "--python" in guidance, "Missing Python guidance is incomplete")
        extra = {}
        if panel.cp314:
            require("Python 3.14 (実験用)" in panel.windowTitle() and "3.12には切り替えません" in guidance,
                    "The experimental profile is not clearly isolated")
            require(panel.root.name.endswith("-cp314-win-amd64-cu128") and not panel.root.exists(),
                    "Invalid CP314 selection must not write its runtime root")
            extra = {"profile":"cp314", "fallback": False}
        panel.close()
        print(json.dumps({"schema": "hunyuan15-windows-missing-python-v1",
                          "ok": True, "downloaded": False, "gpu_tested": False, **extra}))
        return 0
    QTest.mouseClick(panel.models_button, Qt.MouseButton.LeftButton)
    dialog = panel.child
    require(isinstance(dialog, ModelsDialog) and
            QTest.qWaitForWindowExposed(dialog, 5000), "Model dialog is not exposed")
    require(not dialog.grab().isNull(), "Model dialog did not paint")
    require(dialog.mode.currentData() == "text", "Text route was not selected")
    text_details = dialog.details.text()
    require(dialog.entries["text"]["repo"] in text_details, "Text model details missing")
    # This is synthetic UI consent only. Fail closed even if a regression
    # mistakenly starts an acquisition while changing the controls.
    attempted_downloads = []

    def refuse_test_download(*args, **kwargs):
        attempted_downloads.append(True)
        raise RuntimeError("Downloads are forbidden in the UI smoke")

    dialog.acquire = refuse_test_download
    require(not dialog.answer.isChecked() and not dialog.fetch.isEnabled() and
            not dialog.repair.isChecked() and not dialog.repair.isEnabled() and
            dialog.job is None, "Repair must default off with the download gate closed")
    dialog.answer.setText("Synthetic test only (no network or provider consent)")
    QTest.keyClick(dialog.answer, Qt.Key.Key_Space)
    require(dialog.answer.isChecked() and dialog.repair.isEnabled(),
            "Synthetic intent did not enable the repair option")
    QTest.keyClick(dialog.repair, Qt.Key.Key_Space)
    require(dialog.repair.isChecked() and dialog.job is None and not attempted_downloads,
            "Repair intent must not start a download")
    QTest.keyClick(dialog.mode, Qt.Key.Key_Down)
    image_details = dialog.details.text()
    require(dialog.mode.currentData() == "image" and image_details != text_details and
            dialog.entries["image"]["repo"] in image_details, "Image mode did not update")
    require(not dialog.answer.isChecked() and not dialog.fetch.isEnabled() and
            not dialog.repair.isEnabled() and not dialog.repair.isChecked() and
            dialog.job is None and not attempted_downloads, "Changing modes must reset repair and consent")
    QTest.keyClick(dialog.mode, Qt.Key.Key_Up)
    require(dialog.mode.currentData() == "text" and dialog.details.text() == text_details,
            "Returning to text did not restore its model details")
    QTest.mouseClick(dialog.close_button, Qt.MouseButton.LeftButton)
    require(panel.child is None and panel.models_button.isEnabled() and
            not panel.render_button.isEnabled(), "Model dialog did not close cleanly")
    panel.close()
    print(json.dumps({"schema": "hunyuan15-windows-ui-v1", "platform": app.platformName(),
                      "modes": ["text", "image", "text"], "downloaded": False,
                      "repair_gate_verified": True,
                      "gpu_tested": False, "ok": True}))
    return 0


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runtime-root",type=Path)
    checks=p.add_mutually_exclusive_group()
    checks.add_argument("--check-bundle",action="store_true")
    checks.add_argument("--check-media",action="store_true")
    checks.add_argument("--check-media-roundtrip",action="store_true")
    checks.add_argument("--check-windows-package",action="store_true")
    checks.add_argument("--check-windows-ui",action="store_true")
    checks.add_argument("--check-windows-missing-python",action="store_true")
    checks.add_argument("--check-windows-cp314-setup",action="store_true")
    p.add_argument("--dev-cp314",action="store_true",help="Use the isolated experimental Windows Python 3.14 profile")
    p.add_argument("--python",type=Path)
    p.add_argument("--ffmpeg",type=Path)
    p.add_argument("--ffprobe",type=Path)
    opts=p.parse_args()
    if opts.dev_cp314 and (os.name!="nt" or opts.check_windows_package):
        p.error("--dev-cp314 requires Windows and is separate from the 3.12 package check")
    if opts.check_windows_cp314_setup and not (opts.dev_cp314 and opts.python):
        p.error("--check-windows-cp314-setup requires --dev-cp314 and --python")
    if opts.check_windows_package:
        from hunyuan15_windows_package_smoke import windows_package_check
        assets=Path(getattr(sys,"_MEIPASS",Path(__file__).resolve().parent))
        result, report=windows_package_check(assets,opts.python,opts.ffmpeg,opts.ffprobe,
            discover=discover_windows_python,windows=os.name=="nt",
            frozen=bool(getattr(sys,"frozen",False) and hasattr(sys,"_MEIPASS")))
        print(json.dumps(report))
        return result
    if opts.check_media_roundtrip:
        from hunyuan15_package_smoke import check_roundtrip, PackageSmokeError
        assets=Path(getattr(sys,"_MEIPASS",Path(__file__).resolve().parent))
        try:
            print(json.dumps(check_roundtrip(media_pair(assets,opts.ffmpeg,opts.ffprobe,windows=os.name=="nt"))))
        except PackageSmokeError as exc:
            print(str(exc),file=sys.stderr)
            return 1
        return 0
    if opts.check_media:
        assets=Path(getattr(sys,"_MEIPASS",Path(__file__).resolve().parent))
        why=check_media_pair(media_pair(assets,opts.ffmpeg,opts.ffprobe,windows=os.name=="nt"))
        print(why or "FFmpeg and FFprobe verified.")
        return int(bool(why))
    if opts.check_bundle:
        from hunyuan15_fetch_snapshot import REGISTRY, _pinned
        assets=Path(getattr(sys,"_MEIPASS",Path(__file__).resolve().parent))
        cfg=[assets/name for name in ("windows_wheels.json","windows_wheel_sizes.json")]
        wheels,sizes=(json.loads(file.read_text(encoding="utf-8")) for file in cfg)
        if not wheels or wheels.keys()!=sizes.keys():
            raise ValueError("専用環境のパッケージ一覧が一致しません。")
        wheel_manifest(assets)
        workers=("hunyuan15_runtime_probe.py","hunyuan15_cp314_imports.py","hunyuan15_worker_dev.py","hunyuan15_native_dev.py",
                 "hunyuan15_condition.py","hunyuan15_snapshot_verify.py")
        for name in workers:
            worker=assets/name
            compile(worker.read_bytes(),name,"exec")
        print(json.dumps({m:len(_pinned(REGISTRY,m)[2]) for m in ("text","image")}))
        return 0
    assets=Path(getattr(sys,"_MEIPASS",Path(__file__).resolve().parent))
    pair=media_pair(assets,opts.ffmpeg,opts.ffprobe,windows=os.name=="nt")
    default=default_windows_root(os.environ) if os.name=="nt" else None
    if opts.runtime_root is None and default is None:
        p.error("--runtime-root is required outside Windows or without LOCALAPPDATA")
    root=opts.runtime_root.absolute() if opts.runtime_root else Path(default)
    factory=discover=None
    runtime_check=check_python
    if opts.dev_cp314:
        default_root=root
        root=profile_root(default_root)
        wheelhouse=root/"wheels"
        sources=wheel_manifest(assets)
        sizes={name: row["size"] for name,row in sources.items()}
        def discover():
            return discover_explicit_cp314(opts.python)
        def factory(parent,base):
            if any(k.resolve()!=k for k in (root,wheelhouse,root/"slots")):
                raise ValueError("実験用の保存先が別のフォルダーに転送されています。")
            return setup_dialog(wheelhouse,sources,sizes,
                        lambda wheels,lock:install_gpu_cached_wheels(default_root,assets,base),parent=parent)
        runtime_check=probe_gpu
    elif os.name=="nt":
        assets=Path(getattr(sys,"_MEIPASS",Path(__file__).resolve().parent))
        sources=json.loads((assets/"windows_wheels.json").read_text(encoding="utf-8"))
        sizes=json.loads((assets/"windows_wheel_sizes.json").read_text(encoding="utf-8"))
        def discover():
            return discover_windows_python(opts.python)
        def factory(parent,base):
            return setup_dialog(root/"wheelhouse",sources,sizes,
                       lambda wheels,lock:install_verified(root,base,wheels,lock),parent=parent)
    app=QApplication(sys.argv[:1])
    make_render=None
    # Check the executables on the worker thread; Qt does not wait on them.
    def check(exe):
        result=runtime_check(exe)
        if result.get("ready") is not True:
            return result
        why=check_media_pair(pair)
        return {"ready":False,"reason":why} if why else result
    if pair is not None:
        make_render=lambda parent:render_dialog(root,pair[0],pair[1],parent,check_runtime=runtime_check)
    panel=RuntimePanel(root,factory,check=check,make_render=make_render,discover=discover,
                       python_override=opts.python is not None,cp314=opts.dev_cp314)
    panel.show()
    if opts.check_windows_ui or opts.check_windows_missing_python or opts.check_windows_cp314_setup:
        return check_windows_ui(panel, app, missing_python=opts.check_windows_missing_python,
                                cp314_setup=opts.check_windows_cp314_setup)
    return app.exec()


if __name__=="__main__":
    sys.exit(main())
