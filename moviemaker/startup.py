"""アプリを開くまで。途中で失敗しても、理由の分からないまま終わらせない。

このファイルは Qt を読み込まない。Qt の部品が欠けた PC でも、ログと、理由を伝える窓を出すため。
"""
import datetime
import importlib
import os
import shutil
import sys

from . import __version__, debuglog

# 作った動画の一覧、保存先、選んだモデル、チャット。画面の並びや見た目の設定が壊れていても、これは引き継ぐ
KEPT = ("create/", "video/", "chat/")
INSTALLED_CHECK = "--installed-check"  # インストーラーが、前の版を片付ける前に、新しい版が起動できるかを聞く
CHECKS = ("--smoke-test", "--full-check")  # 人のいない検査。窓を出して待たせない
RESET_NOTE = ("前の設定では画面を開けなかったため、画面の並びと見た目を最初の状態に戻して開きました。\n"
              "作った動画と編集のファイルは、そのままです。前の設定は、次のファイルに残してあります。\n\n")


def set_aside(settings):
    """今の設定を、ログのフォルダーのファイルに写し、その場所を返す。写し終えるまで、元の設定には触らない。"""
    folder = debuglog.log_dir()
    folder.mkdir(parents=True, exist_ok=True)
    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    place = folder / f"settings-{stamp}.ini"
    if os.path.isfile(settings.fileName()):
        shutil.copyfile(settings.fileName(), place)  # 読み取れない部分も、そのまま残す
        return place
    from PySide6.QtCore import QSettings
    copy = QSettings(str(place), QSettings.Format.IniFormat)
    for key in settings.allKeys():
        copy.setValue(key, settings.value(key))
    copy.sync()
    if copy.status() != QSettings.Status.NoError or len(copy.allKeys()) != len(settings.allKeys()):
        raise OSError(f"設定を写せませんでした: {place}")
    return place


def open_editor(make, load_settings):
    """make() で編集画面を作る。設定のせいで作れなければ、設定を退避して開き直す。戻り値は、画面と、伝える文。"""
    try:
        return make(), ""
    except Exception as exc:
        debuglog.failure("画面を作れませんでした。設定を退避して、開き直します", exc)
        first = exc
    settings = load_settings()
    try:
        place = set_aside(settings)
    except OSError as exc:
        debuglog.failure("設定を退避できませんでした。元の設定には触りません", exc)
        raise first
    kept = {key: settings.value(key) for key in settings.allKeys() if key.startswith(KEPT)}
    for back in ((kept, {}) if kept else ({},)):  # 引き継いだ物が原因なら、空の設定で開く
        settings.clear()
        for key, value in back.items():
            settings.setValue(key, value)
        settings.sync()
        try:
            return make(), RESET_NOTE + str(place)
        except Exception as exc:
            debuglog.failure("設定を戻しても、画面を作れませんでした", exc)
    # 設定が原因ではなかった。利用者の設定を、元に戻す
    from PySide6.QtCore import QSettings
    saved = QSettings(str(place), QSettings.Format.IniFormat)
    for key in saved.allKeys():
        settings.setValue(key, saved.value(key))
    settings.sync()
    raise first


def show(message):
    """Qt を使わずに、窓で文を伝える。"""
    if os.name == "nt":
        import ctypes
        ctypes.windll.user32.MessageBoxW(None, message, "MovieMaker", 0x10)
    elif sys.stderr:
        print(message, file=sys.stderr)


def failure_message(exc):
    reason = str(exc).strip().splitlines()
    missing = isinstance(exc, ImportError)
    return ("MovieMaker を開けませんでした。\n\n"
            + ("アプリの部品が欠けているか、セキュリティーソフトに止められています。\n"
               "止められたファイルの一覧を確かめてから、MovieMaker を入れ直してください。\n" if missing else
               "もう一度開いてください。同じ窓が続けて出るときは、MovieMaker を入れ直してください。\n")
            + "作った動画と編集のファイルは、消えません。\n\n"
            + f"理由: {reason[0] if reason else type(exc).__name__}\n"
            + f"くわしい記録: {debuglog.log_file()}")


def run():
    """配布版の入口。import から画面が出るまでのどこで失敗しても、ログに残し、日本語の窓で伝える。"""
    if INSTALLED_CHECK in sys.argv[1:]:  # 部品を全部読み込めるかだけを、終了コードで答える。窓も記録も残さない
        try:
            importlib.import_module(".desktop", __package__)
        except Exception:
            return 1
        return 0
    checking = any(flag in sys.argv[1:] for flag in CHECKS)
    if "--smoke-test" not in sys.argv[1:]:  # この検査は、利用者のフォルダーに何も残さない
        debuglog.start(__version__)
    try:
        from .desktop import main
        return main()
    except Exception as exc:
        if checking:
            raise
        debuglog.failure("起動できませんでした", exc)
        show(failure_message(exc))
        return 1
