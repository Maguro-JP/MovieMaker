"""配布したアプリの画面を順に操作し、「AI の準備」、AI 作画、動画編集の書き出し、立ち絵の待機、相談までを通して確かめる。

利用者の PC と同じ物（インストールした exe）で通すため、アプリ自身に持たせる。普段の起動では動かない。
使い方: MovieMaker.exe --full-check 結果を置くディレクトリ [--movie-only | --bundled-python]
--movie-only は、同梱の物だけで最初の動画ができることを確かめる（通信を塞いで動かす）。準備の窓が出たら、通さない。
--bundled-python は、モデルを入れていない版で、同梱の AI 用の Python だけで最初の動画ができることを確かめる。
モデルの取得の窓だけは受け入れ、「AI の準備」を求められるか、ほかの Python が動いたら、通さない。
結果: result.json（段階ごとの秒数と、止まった理由）、画面の PNG、できた動画。画面が固まったときは、stuck.txt に固まった場所。終了コードは、通れば 0。
"""
import faulthandler
import json
import os
import re
import shutil
import sys
import time
import traceback
from pathlib import Path

PROMPT = "夕焼けの砂浜を犬が走る"
SECONDS = 2
SETUP_LIMIT = 40 * 60   # 「AI の準備」とモデルの取得の上限（秒）
MOVIE_LIMIT = 40 * 60   # 作画の上限（秒）
STUCK = 180             # 画面の処理が、これだけ（秒）戻って来なければ、固まったと見なす
SAMPLE = (64, 36)
SPREAD = 40       # 絵の明るさの幅が、これより小さければ、1 色で塗っただけの絵と見なす
STILL = .01       # 前の絵との差が、これより小さければ、動いていない絵と見なす
FROZEN = .25      # 動かない絵が、続けて全体のこの割合を超えたら、途中で固まった動画と見なす
PYTHON = re.compile(r"(?:^|[\\/])(?:python[\d.]*w?|pyw?|uv)(?:\.exe)?$", re.IGNORECASE)


class CheckFailed(Exception):
    pass


def whole_limit(movie_only=False, bundled_python=False):
    """確認の全体の上限（秒）。tools/full_check.ps1 の打ち切りより、5 分早くする。

    外から止められると、止まった理由も、そのときの画面も残らない。"""
    return (25 if movie_only else 40 if bundled_python else 65) * 60


def started(executable, args):
    """起動する物の場所。Windows では、引数が 1 つにつながった文で届く。"""
    if executable:
        return os.fsdecode(executable)
    if not isinstance(args, (str, bytes, os.PathLike)):
        args = next(iter(args), "")
        return os.fsdecode(args)
    line = os.fsdecode(args)
    return line[1:].split('"', 1)[0] if line.startswith('"') else line.split(" ", 1)[0]


_watching = []  # 起動した物を書き留める先。監査フックは外せないので、付けるのは 1 回だけにする
_audited = False


def _audit(event, args):
    if event == "subprocess.Popen" and _watching:
        _watching[-1].append(started(*args[:2]))


def look(path, frames, least=1.0, seconds=None):
    """動画を 1 枚ずつ読み、枚数と絵の中身を確かめる。戻り値は、枚数、明るさの幅、最初の絵との差の最大。

    1 色で塗っただけの絵と、動かない動画を、できた動画として数えない。
    seconds を渡すと、動画の長さと、途中の絵が黒くないか、途中で固まっていないかも確かめる。
    """
    from .pipeline import ffmpeg_run
    width, height = SAMPLE
    done = ffmpeg_run(["-nostdin", "-hide_banner", "-nostats", "-loglevel", "info", "-i", str(path), "-an",
                       "-vf", f"scale={width}:{height}", "-fps_mode", "passthrough",
                       "-f", "rawvideo", "-pix_fmt", "gray", "pipe:1"],
                      capture_output=True, timeout=120)
    if done.returncode:
        raise CheckFailed("できた動画を読めません: " + done.stderr.decode("utf-8", errors="replace")[-300:])
    size = width * height
    count = len(done.stdout) // size
    if not count or frames is not None and count != frames:
        raise CheckFailed(f"動画の枚数が違います: {count} 枚（正しくは {frames} 枚）")
    first = done.stdout[:size]
    spread = max(first) - min(first)
    pictures = [done.stdout[at:at + size] for at in range(0, count * size, size)]
    # 待機の動画は最初の絵に戻って終わるので、最後の絵だけとは比べない。
    change = max(difference(first, picture) for picture in pictures)
    if spread < SPREAD:
        raise CheckFailed(f"絵がほぼ 1 色です（明るさの幅 {spread}）")
    if change < least:
        raise CheckFailed(f"絵が動いていません（差 {change:.2f}）")
    seen = {"frames": count, "spread": spread, "change": round(change, 2)}
    if seconds is None:
        return seen
    found = re.search(r"Duration: (\d+):(\d+):([\d.]+)", done.stderr.decode("utf-8", errors="replace"))
    length = int(found[1]) * 3600 + int(found[2]) * 60 + float(found[3]) if found else 0.
    if abs(length - seconds) > .1:
        raise CheckFailed(f"動画の長さが違います: {length:.2f} 秒（正しくは {seconds} 秒）")
    spreads = [max(picture) - min(picture) for picture in pictures]
    if min(spreads) < SPREAD:
        raise CheckFailed(f"{spreads.index(min(spreads)) + 1} 枚目の絵がほぼ 1 色です（明るさの幅 {min(spreads)}）")
    longest = run = 0
    for before, after in zip(pictures, pictures[1:]):
        run = run + 1 if difference(before, after) < STILL else 0
        longest = max(longest, run)
    if longest > count * FROZEN:
        raise CheckFailed(f"途中の絵が {longest} 枚続けて動いていません")
    return {**seen, "length": round(length, 2), "least_spread": min(spreads), "longest_still": longest}


def difference(one, other):
    return sum(abs(a - b) for a, b in zip(one, other)) / len(one)


class FullCheck:
    def __init__(self, app, window, folder, *, setup_limit=SETUP_LIMIT, movie_limit=MOVIE_LIMIT, movie_only=False,
                 bundled_python=False, total_limit=None):
        self.movie_only, self.bundled_python = movie_only, bundled_python
        self.launched, self.told, self.heard = [], [], None  # 起動した物、作成の途中の知らせ、知らせを聞いている作成
        self.app, self.window, self.folder = app, window, Path(folder)
        self.setup_limit, self.movie_limit = setup_limit, movie_limit
        self.total_limit = total_limit or whole_limit(movie_only, bundled_python)
        self.until = time.monotonic() + self.total_limit
        self.movie = self.folder / "movie.mp4"
        self.record = {"ok": False, "steps": [], "error": ""}
        self._place, self._told_alive = None, 0  # 固まった場所を書くファイルと、動いていると最後に伝えた時刻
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

    def alive(self):
        """画面の処理が戻って来ていることを伝える。STUCK 秒伝えなければ、全部のスレッドの場所を書いて終わる。

        固まった画面では、上限の時間を見る所まで戻らない。Python の外で待っていても書けるように、faulthandler に任せる。"""
        now = time.monotonic()
        if self._place is not None and now - self._told_alive >= min(1, STUCK / 10):
            self._told_alive = now
            faulthandler.dump_traceback_later(STUCK, exit=True, file=self._place)

    def shot(self, widget, name):
        self.app.processEvents()
        widget.grab().save(str(self.folder / f"{name}.png"))

    def wait(self, check, seconds, what):
        limit = time.monotonic() + seconds
        while time.monotonic() < min(limit, self.until):
            self.alive()
            self.app.processEvents()
            self.look_for_trouble()
            found = check()
            if found:
                return found
            time.sleep(.02)
        if self.until < limit:
            raise CheckFailed(f"{what}の途中で、確認の全体の上限（{self.total_limit} 秒）を過ぎました")
        raise CheckFailed(f"{what}が {seconds} 秒で終わりませんでした")

    def step(self, name, action):
        begun = time.monotonic()
        # 固まったまま終わったときに、どこまで進んだかを残す。済めば消える
        self.record["error"] = f"「{name}」の途中で、画面が {STUCK} 秒動かなくなりました。固まった場所は stuck.txt にあります。"
        self.save()
        self.alive()
        detail = action()
        self.app.processEvents()
        self.look_for_trouble()
        self.record["steps"].append({"name": name, "seconds": round(time.monotonic() - begun, 1), **(detail or {})})
        self.record["error"] = ""
        self.save()

    def ask(self):
        """「指示」タブに書いて「動画を作成」を押す。保存先を選ぶ窓だけは、決めた場所を選んだことにする。"""
        from unittest.mock import patch
        from . import fine_choice
        self.window._show_editor_tab(0)  # 最初の画面では、まだ出ていない
        panel = self.window.instructions
        panel.prompt.setPlainText(PROMPT)
        panel.engine.setCurrentIndex(panel.engine.findData("turbo"))
        panel.density.setCurrentIndex(panel.density.findData(fine_choice.FINE))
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
        self.listen()
        # 準備の窓が閉じるのを待つ間に、作成まで終わっていることがある。そのときは結果が残っている
        self.wait(lambda: self.window._instruction_job or any(self.window._instruction_result),
                  30, "準備のあとに作成を続ける動き")
        return {"mode": box.plan.kind}

    def agree(self, box, before, after):
        """出てきた窓の大きさを見て同意し、入れ終わって窓が自分で閉じるまでを見る。"""
        self.shot(box, before)
        if self.bundled_python and any(item.profile is None for item in box.plan.items):
            from . import bundled_ai
            raise CheckFailed("「AI の準備」を求めました。同梱の AI 用の Python を使えません: "
                              + (bundled_ai.problem(bundled_ai.folder()) if bundled_ai.folder() else "同梱していません"))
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

    def listen(self):
        """作成の途中の知らせを聞く。代わりの作り方で仕上げたことは、できた動画からは分からない。"""
        job = self.window._instruction_job
        if job is not None and job is not self.heard:
            self.heard = job
            job.stage.connect(lambda title, detail: self.told.append((title, detail)))

    def only_bundled(self):
        """できた動画が、同梱の AI 用の Python だけで、代わりの作り方をせずに作った物かを確かめる。"""
        from . import bundled_ai
        from .ai_movie import BLEND_NOTICES, PLAINER_NOTICES
        pythons = [name for name in self.launched if PYTHON.search(name)]
        others = sorted({name for name in pythons if not bundled_ai.is_bundled(name)})
        if others:
            raise CheckFailed("同梱の物でない Python が動きました: " + "、".join(others))
        if not pythons:
            raise CheckFailed("同梱の AI 用の Python が動いていません")
        for title, detail in self.told:
            if detail in (*BLEND_NOTICES, *PLAINER_NOTICES) or "ぼやけ" in detail or "描き直せない" in detail:
                raise CheckFailed(f"代わりの作り方で仕上げました: {title}  {detail}")
        return {"ai_python_launches": len(pythons)}

    def make(self):
        self.listen()
        try:
            self.wait(lambda: self.window._instruction_job is None, self.movie_limit, "動画の作成")
        finally:
            self.shot(self.window, "4-made")
        path, error, _stopped = self.window._instruction_result
        if error or not path:
            raise CheckFailed(f"動画の作成が止まりました: {error or '保存先がありません'}")
        seen = look(path, SECONDS * self.fps, seconds=SECONDS)
        return {**seen, **self.only_bundled()} if self.bundled_python else seen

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
        from .movie_player import MediaStatus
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
            while studio.player.mediaStatus() == MediaStatus.LoadingMedia and time.monotonic() < until:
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
        self.watch()
        stuck = self.folder / "stuck.txt"
        self._place = open(stuck, "w", encoding="utf-8")
        with (patch.object(sys, "excepthook", self.crashed), patch.object(QMessageBox, "warning", self.warned),
              patch.object(QMessageBox, "critical", self.warned)):
            try:
                return self.run_steps()
            finally:
                _watching.remove(self.launched)
                faulthandler.cancel_dump_traceback_later()
                self._place.close()
                self._place = None
                stuck.unlink(missing_ok=True)

    def watch(self):
        """動画を作る処理が起動する物を、起動する所ごとでなく、Python の監査フックで聞く。

        聞こえるのは subprocess で起動した物だけ。相談は QProcess を使うので、数に入らない。"""
        global _audited
        if not _audited:
            sys.addaudithook(_audit)
            _audited = True
        _watching.append(self.launched)

    def run_steps(self):
        self.save()  # 途中で落ちたときに、前の回の結果を残さない
        try:
            if self.movie.exists():
                raise CheckFailed(f"前の回の動画が残っています。結果を置く場所を、新しいディレクトリにしてください: {self.folder}")
            self.step("指示を書いて作成を押す", self.ask)
            self.step("モデルの取得" if self.bundled_python else "AI の準備", self.prepare)
            self.step("動画の作成", self.make)
            self.step("動画編集と書き出し", self.edit)
            if not self.movie_only and not self.bundled_python:  # この 2 つは、最初の動画に要らない部品とモデルを使う
                self.step("立ち絵の待機", self.idle)
                self.step("相談", self.consult)
            self.record["ok"] = True
        except Exception as error:  # 画面の部品のどこで止まっても、理由を結果に残す
            self.record["error"] = str(error) if isinstance(error, CheckFailed) else traceback.format_exc()
            self.record["last_told"] = [f"{title}  {detail}" for title, detail in self.told[-5:]]
        self.save()  # 止める間に外から終わらされても、理由を残す
        self.stop_work()
        return 0 if self.record["ok"] else 1

    def stop_work(self):
        """途中で止まったときに、動いている準備と作成を終える。アプリだけが終わると、AI 用の Python が残る。"""
        from .first_setup import FirstSetup
        job = self.window._instruction_job
        if job is not None:
            self.window.stop_instruction()
            job.wait(20000)
        talk = self.window.conversation.process
        if talk.processId():
            talk.kill()
            talk.waitForFinished(5000)
        for box in (getattr(place, "_setup_offer", None) for place in (self.window, self.window.chat)):
            if isinstance(box, FirstSetup) and box.running():
                box.cancel()
                until = time.monotonic() + 20
                while box.running() and time.monotonic() < until:
                    self.app.processEvents()
                    time.sleep(.02)
