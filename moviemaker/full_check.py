"""配布したアプリの画面を順に操作し、「AI の準備」、AI 作画、動画編集の書き出し、立ち絵の待機、相談までを通して確かめる。

利用者の PC と同じ物（インストールした exe）で通すため、アプリ自身に持たせる。普段の起動では動かない。
使い方: MovieMaker.exe --full-check 結果を置くディレクトリ [--movie-only]
--movie-only は、同梱の物だけで最初の動画ができることを確かめる（通信を塞いで動かす）。準備の窓が出たら、通さない。
結果: result.json（段階ごとの秒数と、止まった理由）、画面の PNG、できた動画。終了コードは、通れば 0。
"""
import json
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path

PROMPT = "夕焼けの砂浜を犬が走る"
SECONDS = 2
SETUP_LIMIT = 40 * 60   # 「AI の準備」とモデルの取得の上限（秒）
MOVIE_LIMIT = 40 * 60   # 作画の上限（秒）
SAMPLE = (64, 36)


class CheckFailed(Exception):
    pass


def look(path, frames, least=1.0):
    """動画を 1 枚ずつ読み、枚数と絵の中身を確かめる。戻り値は、枚数、明るさの幅、最初の絵との差の最大。

    1 色で塗っただけの絵と、動かない動画を、できた動画として数えない。
    """
    from .pipeline import find_ffmpeg
    width, height = SAMPLE
    done = subprocess.run([find_ffmpeg(), "-nostdin", "-loglevel", "error", "-i", str(path), "-an",
                           "-vf", f"scale={width}:{height}", "-fps_mode", "passthrough",
                           "-f", "rawvideo", "-pix_fmt", "gray", "pipe:1"],
                          capture_output=True, timeout=120, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    if done.returncode:
        raise CheckFailed("できた動画を読めません: " + done.stderr.decode("utf-8", errors="replace")[-300:])
    size = width * height
    count = len(done.stdout) // size
    if not count or frames is not None and count != frames:
        raise CheckFailed(f"動画の枚数が違います: {count} 枚（正しくは {frames} 枚）")
    first = done.stdout[:size]
    spread = max(first) - min(first)
    # 待機の動画は最初の絵に戻って終わるので、最後の絵だけとは比べない。
    change = max(sum(abs(a - b) for a, b in zip(first, done.stdout[at:at + size])) / size
                 for at in range(0, len(done.stdout), size))
    if spread < 40:
        raise CheckFailed(f"絵がほぼ 1 色です（明るさの幅 {spread}）")
    if change < least:
        raise CheckFailed(f"絵が動いていません（差 {change:.2f}）")
    return {"frames": count, "spread": spread, "change": round(change, 2)}


class FullCheck:
    def __init__(self, app, window, folder, *, setup_limit=SETUP_LIMIT, movie_limit=MOVIE_LIMIT, movie_only=False):
        self.movie_only = movie_only
        self.app, self.window, self.folder = app, window, Path(folder)
        self.setup_limit, self.movie_limit = setup_limit, movie_limit
        self.movie = self.folder / "movie.mp4"
        self.record = {"ok": False, "steps": [], "error": ""}
        self.troubles = []  # 出てきた警告の窓の文と、画面の処理の中で起きた例外

    def warned(self, _parent, title, text, *_args):
        """警告の窓の代わり。本物は誰かが閉じるまで待つので、上限の時間も効かずに止まる。"""
        from PySide6.QtWidgets import QMessageBox
        self.troubles.append(f"「{title}」の窓が出ました: {text}")
        return QMessageBox.StandardButton.Ok

    def crashed(self, kind, value, trace):
        """画面の処理の中の例外は、呼び出し元に届かない。拾わないと、画面が壊れていても通ったことになる。"""
        self.troubles.append("".join(traceback.format_exception(kind, value, trace)))
        self.hook(kind, value, trace)

    def look_for_trouble(self):
        if self.troubles:
            raise CheckFailed("\n".join(self.troubles))

    def save(self):
        (self.folder / "result.json").write_text(json.dumps(self.record, ensure_ascii=False, indent=2), encoding="utf-8")

    def shot(self, widget, name):
        self.app.processEvents()
        widget.grab().save(str(self.folder / f"{name}.png"))

    def wait(self, check, seconds, what):
        limit = time.monotonic() + seconds
        while time.monotonic() < limit:
            self.app.processEvents()
            self.look_for_trouble()
            found = check()
            if found:
                return found
            time.sleep(.02)
        raise CheckFailed(f"{what}が {seconds} 秒で終わりませんでした")

    def step(self, name, action):
        begun = time.monotonic()
        detail = action()
        self.app.processEvents()
        self.look_for_trouble()
        self.record["steps"].append({"name": name, "seconds": round(time.monotonic() - begun, 1), **(detail or {})})
        self.save()

    def ask(self):
        """「指示」タブに書いて「動画を作成」を押す。保存先を選ぶ窓だけは、決めた場所を選んだことにする。"""
        from unittest.mock import patch
        self.window._show_editor_tab(0)  # 最初の画面では、まだ出ていない
        panel = self.window.instructions
        panel.prompt.setPlainText(PROMPT)
        panel.engine.setCurrentIndex(panel.engine.findData("turbo"))
        panel.seconds.setValue(SECONDS)
        if not panel.run_button.isEnabled():
            raise CheckFailed("指示を書いても、作成のボタンを押せません")
        self.fps = panel.fps.value()
        self.shot(self.window, "1-ask")
        with patch("moviemaker.instruction.QFileDialog.getSaveFileName", return_value=(str(self.movie), "")):
            panel.run_button.click()

    def prepare(self):
        """要る物がまだなら、出てきた窓で「まとめて準備して作る」を押し、窓が自分で閉じて作成が続くまでを見る。"""
        from .first_setup import FirstSetup
        if self.window._instruction_job is not None:
            return {"skipped": True}
        box = getattr(self.window, "_setup_offer", None)
        if self.movie_only and box is not None:
            self.shot(box, "2-offer")
            raise CheckFailed("取得を求める窓が出ました: " + "、".join(item.name for item in box.plan.items))
        if not isinstance(box, FirstSetup):
            raise CheckFailed("作成が始まらず、AI の準備の案内も出ません")
        self.agree(box, "2-offer", "3-setup")
        # 準備の窓が閉じるのを待つ間に、作成まで終わっていることがある。そのときは結果が残っている
        self.wait(lambda: self.window._instruction_job or any(self.window._instruction_result),
                  30, "準備のあとに作成を続ける動き")
        return {"mode": box.plan.kind}

    def agree(self, box, before, after):
        """出てきた窓の大きさを見て同意し、入れ終わって窓が自分で閉じるまでを見る。"""
        self.shot(box, before)
        if box.plan.shortage():
            raise CheckFailed("空き容量が足りません: " + box.facts.warning.text())
        box.start_button.click()
        try:
            self.wait(lambda: not box.running(), self.setup_limit, "AI の準備")
        finally:
            self.shot(box, after)
            with (self.folder / "setup.log").open("a", encoding="utf-8") as log:
                log.write("\n".join([*box.log, ""]))
        if box.outcome != "ok":
            raise CheckFailed(f"AI の準備が「{box.stopped_at}」で止まりました: {box.message.text()}")

    def make(self):
        try:
            self.wait(lambda: self.window._instruction_job is None, self.movie_limit, "動画の作成")
        finally:
            self.shot(self.window, "4-made")
        path, error, _stopped = self.window._instruction_result
        if error or not path:
            raise CheckFailed(f"動画の作成が止まりました: {error or '保存先がありません'}")
        return look(path, SECONDS * self.fps)

    def idle(self):
        """チャットの見本のボタンと「送信」で、立ち絵の待機を作る。"""
        window = self.window
        window._show_editor_tab(2)
        window.video_mode.setCurrentIndex(window.video_mode.findData("portrait"))
        window.sample_idle()
        window.chat.send()
        # 送った時点で始まっていれば、それを見る（画面を進めると、すぐ終わる作成は見る前に終わる）
        job = window._instruction_job or self.wait(lambda: window._instruction_job, 30, "立ち絵の待機を始める操作")
        frames = job.request.seconds * job.request.fps
        try:
            self.wait(lambda: window._instruction_job is None, self.movie_limit, "立ち絵の待機の作成")
        finally:
            self.shot(window, "5-idle")
            if window._preview_dialog is not None:
                window._preview_dialog.reject()
        path, error, _stopped = window._instruction_result
        if error or not path:
            raise CheckFailed(f"立ち絵の待機が止まりました: {error or '保存先がありません'}")
        shutil.copyfile(path, self.folder / "idle.mp4")
        return look(path, frames, least=.1)  # 体の一部だけが動くので、画面全体の差は小さい

    def consult(self):
        """チャットに書いて「相談」を押し、返事が来るまでを見る。"""
        from PySide6.QtCore import QProcess
        from .chat import _LOG_HINT
        from .first_setup import FirstSetup
        chat, talk = self.window.chat, self.window.conversation
        self.window._show_editor_tab(2)
        chat.input.setPlainText("夕焼けの海の動画に合う字幕を 1 つ考えてください。")
        chat.ask_button.click()
        box = getattr(chat, "_setup_offer", None)
        if isinstance(box, FirstSetup) and box.isVisible():  # 相談のモデルは、ここで初めて要る
            self.agree(box, "7-offer", "7-setup")
        if talk.process.state() == QProcess.ProcessState.NotRunning:
            raise CheckFailed("相談が始まりません: " + talk.entries[-1]["content"])
        try:
            self.wait(lambda: talk.process.state() == QProcess.ProcessState.NotRunning, self.movie_limit, "相談の返事")
            self.app.processEvents()
        finally:
            self.shot(self.window, "7-consult")
        reply = talk.entries[-1]
        # 失敗の案内も、返事と同じ並びに出る。案内は、必ずログの場所の文で終わる。
        words = reply["content"].removeprefix("相談（編集なし）").strip()
        if talk.process.exitCode() or reply["role"] != "assistant" or not words or words.endswith(_LOG_HINT):
            raise CheckFailed("相談の返事がありません: " + reply["content"])
        return {"reply": reply["content"]}

    def edit(self):
        """AI 作画の動画を動画編集で開き、チャットで直して書き出す。"""
        from unittest.mock import patch
        from .chat import studio_command
        from PySide6.QtMultimedia import QMediaPlayer
        from .studio import Studio
        studio = Studio(self.window._settings, self.window)
        try:
            studio.add_paths([str(self.movie)], initial=True)
            studio.show()
            for text in ("少し明るくして", "字幕「夕焼け」", "スローにして"):
                studio_command(studio, text)
            clip = studio.movie.clips[0]
            if clip.brightness <= 0 or clip.caption != "夕焼け" or clip.speed >= 1:
                raise CheckFailed(f"チャットの直しが動画に入っていません: {clip}")
            seconds = sum(clip.duration for clip in studio.movie.clips)
            output = self.folder / "edited.mp4"
            with patch("moviemaker.studio.QFileDialog.getSaveFileName", return_value=(str(output), "")):
                studio.export_button.click()
            if studio.job is None:
                raise CheckFailed(f"書き出しが始まりません: {studio.status.text()}")
            try:
                self.wait(lambda: studio.job is None, 300, "書き出し")
            finally:
                self.shot(studio, "6-edit")
            if not output.is_file():
                raise CheckFailed(f"書き出しが止まりました: {studio.status.text()}")
            seen = look(output, None)
            if abs(seen["frames"] / self.fps - seconds) > .2:
                raise CheckFailed(f"書き出した動画の長さが違います: {seen['frames']} 枚（正しくは {seconds:.2f} 秒）")
            return {"length": round(seconds, 2), **seen}
        finally:
            # 画面を閉じる操作で終える。閉じないと、再生の部品が動画を開いたままになり、Windows では消せない。
            if studio.job is not None:
                # 動いたままの処理を残すと、終了コードを返す前に、アプリごと異常終了する。
                studio.job.requestInterruption()
                studio.job.wait(20000)
                self.app.processEvents()
            # 読み込みの途中で閉じても、裏の読み込みが終わるまで動画は開いたままになる。
            until = time.monotonic() + 20
            while studio.player.mediaStatus() == QMediaPlayer.MediaStatus.LoadingMedia and time.monotonic() < until:
                self.app.processEvents()
                time.sleep(.01)
            studio.saved = studio.movie
            studio.reject()
            studio.deleteLater()

    def run(self):
        from unittest.mock import patch
        from PySide6.QtWidgets import QMessageBox
        self.folder.mkdir(parents=True, exist_ok=True)
        self.hook = sys.excepthook
        with (patch.object(sys, "excepthook", self.crashed), patch.object(QMessageBox, "warning", self.warned),
              patch.object(QMessageBox, "critical", self.warned)):
            return self.run_steps()

    def run_steps(self):
        self.save()  # 途中で落ちたときに、前の回の結果を残さない
        try:
            if self.movie.exists():
                raise CheckFailed(f"前の回の動画が残っています。結果を置く場所を、新しいディレクトリにしてください: {self.folder}")
            self.step("指示を書いて作成を押す", self.ask)
            self.step("AI の準備", self.prepare)
            self.step("動画の作成", self.make)
            self.step("動画編集と書き出し", self.edit)
            if not self.movie_only:  # この 2 つのモデルは、同梱していない
                self.step("立ち絵の待機", self.idle)
                self.step("相談", self.consult)
            self.record["ok"] = True
        except Exception as error:  # 画面の部品のどこで止まっても、理由を結果に残す
            self.record["error"] = str(error) if isinstance(error, CheckFailed) else traceback.format_exc()
        if self.window._instruction_job is not None:
            self.window.stop_instruction()
            self.window._instruction_job.wait(20000)
        self.save()
        return 0 if self.record["ok"] else 1
