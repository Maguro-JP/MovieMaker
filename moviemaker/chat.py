"""A conversation shared by creation, retakes and the video timeline."""
import json
from pathlib import Path
import re
import unicodedata
from PySide6.QtCore import QObject, QTimer, Signal, Qt, QProcess
from PySide6.QtGui import QKeySequence, QShortcut, QTextCursor
from PySide6.QtWidgets import (QWidget,QDialog,QVBoxLayout,QHBoxLayout,QLabel,QPlainTextEdit,
                               QPushButton,QTextBrowser)
from .chat_commands import edit_movie, match, acting, describe, bounded, asks_export
from . import chat_guide, edit_advice, net_route
from .ai_movie import NO_BASE, NO_SPACE, NO_START, ai_python, external_launch, without_bundle_paths, without_python_settings
from .window_fit import keep_inside


class Conversation(QObject):
    changed = Signal()
    _looked = Signal(str)  # 相談のモデルの照合が済んだ（画面に出す文）

    def __init__(self, settings):
        super().__init__()
        self._looked.connect(self.post)
        self.settings = settings
        try:
            entries = json.loads(settings.value("chat/messages","[]"))
            self.entries = [m for m in entries if isinstance(m,dict) and m.get("role") in ("user","assistant")
                            and isinstance(m.get("content"),str)][-100:]
        except (TypeError,ValueError):
            self.entries = []
        self.pending = None
        self.asked = ""  # モデルに渡した文
        self.stopped = False
        self._ways = net_route.Ways()  # この相談で試す、モデルの配布元へのつなぎ方
        self._unreachable = None  # Windows に、つなぎ方を聞いている間、つながらなかった相談の結果を持っておく
        self._asking = QTimer(self, singleShot=True, interval=net_route.ASK_LIMIT*1000)
        self._asking.timeout.connect(lambda: self.process.kill())
        self.process = QProcess(self)
        self.process.finished.connect(self.finish)
        self.process.errorOccurred.connect(self.failed)

    def post(self, text, role="assistant"):
        if text:
            self.entries.append(dict(role=role,content=text))
        self.entries = self.entries[-100:]
        self.settings.setValue("chat/messages",json.dumps(self.entries,ensure_ascii=False))
        self.changed.emit()

    def ask(self, context, studio=None, editing=False):
        """最後の文を相談のモデルに渡す。studio は、動画の直しの頼みとして読ませる編集画面。editing は、動画編集の画面からの相談か。"""
        if self.process.state()!=QProcess.NotRunning:
            raise ValueError("前の応答を待つか停止してください。")
        python = ai_python(gpu=False)
        self.asked = self.entries[-1]["content"]
        self.pending = (studio,studio.movie,studio.timeline.currentColumn()) if studio else None
        self.stopped = False
        history = [dict(role=m["role"],content=m["content"][:600]) for m in chat_guide.worth_reading(self.entries)[-12:]]
        if studio or editing or re.search("この|今の|いまの|現在|何秒",self.asked):
            # 動画編集のほかの画面では、開いている動画に触れない相談に付けない。「新しい動画」などの語や数字が、答えに混ざるため
            history[-1]["content"] = context+"\n"+history[-1]["content"]
        if studio:
            history = {"messages":history}
        self._ways = net_route.Ways()
        self._python, self._question = python, json.dumps(history).encode()
        self._start()
        self.changed.emit()

    def _start(self):
        """相談の子を動かす。つなぎ方を替えたあとも、同じ文を渡して動かし直す。"""
        from PySide6.QtCore import QProcessEnvironment
        python = self._python
        system = QProcessEnvironment.systemEnvironment()
        env = QProcessEnvironment()
        for name, value in self._ways.environment(without_python_settings(python, {key: system.value(key) for key in system.keys()}, gpu=False)).items():
            env.insert(name, value)
        env.insert("PYTHONIOENCODING", "utf-8")  # 相談のエラーをログで読めるようにする。
        env.insert("PYTHONUTF8", "1")
        from . import writer_model_store
        if folder := writer_model_store.worker_folder():
            env.insert("MOVIEMAKER_WRITER", folder)  # 短編の脚本と同じ物を使い、取得を 1 回で済ませる
        env.insert("PATH", without_bundle_paths({"PATH": env.value("PATH")})["PATH"])
        self.process.setProcessEnvironment(env)
        with external_launch():
            self.process.start(python,["-B",str(Path(__file__).with_name("chat_worker.py"))])
        self.process.write(self._question)
        self.process.closeWriteChannel()

    def _connects_again(self, code, status, raw, err):
        """モデルを取得できなかった相談を、つなぎ方を替えて動かし直すか、Windows に聞き始めたら True を返す。

        聞くのも同じ self.process で行う。画面を待たせず、「相談を停止」もそのまま効く。
        """
        if not code or self.stopped or status == QProcess.CrashExit:
            return False
        cause = net_route.cause_in(err, code)
        if not cause:
            self._ways.keep()  # つながったあとの、別の失敗
            return False
        if self._ways.known(cause):
            self._start()
            return True
        if not self._ways.must_ask(cause):
            self._ways.give_up()
            return False
        self._unreachable = code, status, raw, err
        program, *arguments = net_route.ask_command()
        self._asking.start()
        with external_launch():
            self.process.start(program, arguments)
        self.process.closeWriteChannel()
        return True

    def _examine(self, output, code):
        """同梱の AI の部品が壊れていないかを、裏で確かめる。壊れていれば、次の相談で、AI の準備を始められる。"""
        import threading
        from . import bundled_ai
        python = getattr(self, "_python", None)
        if bundled_ai.is_bundled(python):
            threading.Thread(target=bundled_ai.examine, args=(python, output, code), daemon=True).start()

    def _look_for_damage(self, usual):
        """相談のモデルを読めなかったとき、取得済みのファイルを照合する。1.5 GB を読むので、画面を止めずに裏で行う。

        壊れていれば、次の相談で取得し直せるようにして伝える。壊れていなければ、いつもの文 usual を出す。"""
        import os
        import threading
        from . import bundled_ai, debuglog, model_repair, writer_model_store
        env = {"MOVIEMAKER_WRITER": os.environ.get("MOVIEMAKER_WRITER") or writer_model_store.worker_folder()}
        python = getattr(self, "_python", None)

        def waiting(text):
            try:
                self._looked.emit(text)
            except RuntimeError:
                pass  # 照合の間に、画面が閉じられた

        def look():
            try:
                text = model_repair.repair({"task": "scenario"}, env, tell=waiting)
                if not text and bundled_ai.examine(python, None, 1):
                    text = bundled_ai.BROKEN
            except Exception as error:
                debuglog.write("相談のモデルを照合できませんでした", f"{type(error).__name__}: {error}")
                text = ""
            try:
                self._looked.emit("相談（編集なし）  "+(text or usual))
            except RuntimeError:
                pass  # 照合の間に、画面が閉じられた
        self.post("相談が途中で止まりました。取得済みのモデルのファイルが壊れていないかを確かめています。")
        threading.Thread(target=look, daemon=True).start()

    def failed(self, error):
        if error == QProcess.FailedToStart:
            if self._unreachable:
                self.finish(0, None)  # Windows に聞けなかった。初めの失敗を伝える
                return
            self.pending = None
            from . import debuglog
            debuglog.write("相談の起動失敗", self.process.errorString())
            self._examine(None, 1)
            self.post("相談用の Python を起動できませんでした。ヘルプメニューの「はじめに・使い方…」から AI の準備をもう一度行ってください。原因の全文は「ヘルプ」→「ログのディレクトリを開く」の moviemaker.log にあります。")

    def finish(self, code, status):
        raw = bytes(self.process.readAllStandardOutput())
        err = bytes(self.process.readAllStandardError()).decode("utf-8", "replace")
        if self._unreachable:
            self._asking.stop()
            (code, status, *kept), self._unreachable = self._unreachable, None
            if not self.stopped and self._ways.answer(raw.decode("utf-8", "replace").splitlines()):
                self._start()
                return
            self._ways.give_up()
            raw, err = kept
        elif self._connects_again(code, status, raw, err):
            return
        elif not code:
            self._ways.keep()
        err = self._ways.hide(err)
        pending,self.pending = self.pending,None
        if code or err.strip():
            from . import debuglog
            debuglog.write(f"相談の処理（終了コード {code}）", err[-20000:])
            if code and not self.stopped and chat_failure_message(err) != UNKNOWN_FAILURE:
                self._examine(err, code)  # 原因の分からない失敗は、このあとの _look_for_damage が、モデルと一緒に調べる
        try:
            if code:
                raise ValueError
            answer = json.loads(raw)
            if not pending:
                answer = chat_guide.tidied(answer)
                if not answer:
                    raise ValueError
                answer = chat_guide.lead(self.asked)+answer
            if pending and not self.stopped:
                try:
                    self.post(propose(*pending,answer,self.asked))
                except (ValueError,RuntimeError,TypeError,AttributeError):
                    self.post(NOT_FOUND)
                return
        except ValueError:
            answer = chat_failure_message(err)
            if code and not self.stopped and answer == UNKNOWN_FAILURE:
                self._look_for_damage(answer)  # 壊れたモデルの失敗の文は、部品ごとに違う。原因の分からない物は、全部照合する
                return
        self.post("相談を停止しました。" if self.stopped else "相談（編集なし）  "+answer)


_LOG_HINT = "原因の全文は「ヘルプ」→「ログのディレクトリを開く」の moviemaker.log にあります。"
UNKNOWN_FAILURE = "相談を実行できませんでした。" + _LOG_HINT
_NETWORK_MARKS = ("ConnectionError", "ConnectTimeout", "ReadTimeout", "LocalEntryNotFoundError",
                  "OfflineModeIsEnabled", "NameResolutionError", "MaxRetryError")


def chat_failure_message(stderr):
    """相談の子プロセスが失敗したときの案内を、標準エラーの内容から選ぶ。"""
    if "ModuleNotFoundError" in stderr:
        return ("相談に使う部品が AI 環境に入っていません。ヘルプメニューの「はじめに・使い方…」から"
                "AI の準備をもう一度行ってください。" + _LOG_HINT)
    if any(mark in stderr for mark in NO_BASE):
        return NO_START + _LOG_HINT
    if NO_SPACE in stderr:
        return "ディスクの空きが足りず、相談が止まりました。不要なファイルを消して空きを作ってから、もう一度送ってください。" + _LOG_HINT
    if any(mark in stderr for mark in _NETWORK_MARKS):
        return ("相談用のモデルをダウンロードできませんでした。インターネットにつながっているかを確かめてから、"
                "もう一度送ってください。" + _LOG_HINT)
    if "out of memory" in stderr.lower() or "MemoryError" in stderr:
        return "メモリーが足りず、相談を実行できませんでした。ほかのアプリを閉じてから、もう一度送ってください。" + _LOG_HINT
    return UNKNOWN_FAILURE


def window(owner, panel):
    """panel を入れた、別の窓。owner の中央に出て、Esc で閉じる。"""
    win = QDialog(owner)
    keep_inside(win)
    win.setWindowTitle("制作チャット")
    win.resize(435,550)
    QVBoxLayout(win).addWidget(panel)
    return win


def popup(owner, handler, context, place=None, screen=chat_guide.MAIN):
    """owner の制作チャットを出す。place は、チャットを別の窓にせずに owner の中へ置く関数で、置いた部品を返す。

    screen は、使い方の質問に、どの画面の操作で答えるか（chat_guide）。"""
    if not hasattr(owner,"chat_window"):
        session = getattr(owner.parent(),"conversation",None)
        if session is None:
            from PySide6.QtCore import QSettings
            session = Conversation(getattr(owner,"settings",QSettings("Maguro-JP","MovieMaker")))
        owner.chat_panel = Chat(session,handler,context,screen)
        if place:
            owner.chat_window = place(owner.chat_panel)
        else:
            owner.chat_window = window(owner,owner.chat_panel)
    if owner.chat_window.isWindow():
        owner.chat_window.show()
        owner.chat_window.raise_()
    owner.chat_panel.refresh()
    owner.chat_panel.input.setFocus()


class Chat(QWidget):
    setup_ended = Signal(bool)  # 相談から始めた AI の準備が済んだか（断ったとき、終わらなかったときは False）

    def __init__(self, conversation, handler, context, screen=chat_guide.MAIN):
        super().__init__()
        self.screen = screen
        self.session,self.handler,self.context = conversation,handler,context
        layout = QVBoxLayout(self)
        self.title = QLabel()
        self.title.setTextFormat(Qt.PlainText)
        self.title.setWordWrap(True)
        layout.addWidget(self.title)
        self.log = QTextBrowser(objectName="messages")
        self.log.setMinimumHeight(28)
        self.log.setSizePolicy(self.log.sizePolicy().horizontalPolicy(), self.log.sizePolicy().Policy.Ignored)
        self.log.setPlaceholderText("ここに制作履歴が表示されます")
        self.log.setOpenLinks(False)
        layout.addWidget(self.log,1)
        self.input = QPlainTextEdit(objectName="composer")
        self.input.setPlaceholderText("変更したい点を入力  Ctrl+Enter で送信")
        self.input.setFixedHeight(72)
        self.input.setTabChangesFocus(True)  # Tab で「送信」などのボタンへ進む
        self.input.setMaximumBlockCount(100)
        layout.addWidget(self.input)
        row = QHBoxLayout()
        layout.addLayout(row)
        for title,fn in (("履歴消去",self.clear),("相談",self.consult),("送信",self.send)):
            b = QPushButton(title)
            if title=="送信":
                b.setObjectName("export")
                b.setToolTip("Ctrl + Enter でも送信できます。")
            b.setAutoDefault(False)
            b.clicked.connect(fn)
            row.addWidget(b)
            if title=="相談":
                b.setToolTip("ローカルQwenで相談します。要るモデルがまだ無いときは、大きさを見せてから取得します。処理中は停止できます。")
                self.ask_button = b
            if title=="履歴消去":
                erase = b
        self.setTabOrder(b,erase)  # 入力欄から Tab を 1 回押した先を、戻せない「履歴消去」にしない
        # 返事のあとに欄の高さが変わっても（作成履歴が開いたとき）、いちばん新しい返事を見せたままにする。
        self._at_end = True
        bar = self.log.verticalScrollBar()
        bar.actionTriggered.connect(lambda _:setattr(self,"_at_end",bar.sliderPosition() >= bar.maximum()))
        bar.rangeChanged.connect(lambda _low,high:bar.setValue(high) if self._at_end else None)
        # この欄の中にいるときだけ効かせる。窓全体で受けると、最初の画面の同じキーと重なり、どちらも動かなくなる
        QShortcut(QKeySequence("Ctrl+Return"),self,activated=self.send,context=Qt.ShortcutContext.WidgetWithChildrenShortcut)
        conversation.changed.connect(self.refresh)
        self.refresh()

    def clear(self):
        if self.session.process.state()==QProcess.NotRunning:
            self.session.entries.clear()
            self.session.post("")

    def refresh(self):
        from html import escape
        self.title.setText(self.context())
        body = []
        for msg in self.session.entries:
            user = msg["role"]=="user"
            who = "あなた" if user else "MovieMaker"
            content = escape(msg["content"]).replace("\n","<br>")
            body.append(f'<p><b style="color:{"#50adbc" if user else "#9980dc"}">{who}</b><br>{content}</p>')
        self.log.setHtml("".join(body))
        bar = self.log.verticalScrollBar()
        bar.setValue(bar.maximum())
        self._at_end = True
        self.ask_button.setText("相談を停止" if self.session.process.state()!=QProcess.NotRunning else "相談")

    def show_reply_start(self):
        """いちばん新しい返事が欄に収まらないときは、終わりではなく、初めの行から見せる。断った理由を隠さないため。"""
        block, bar = self.log.document().lastBlock(), self.log.verticalScrollBar()
        lines = block.layout()
        if lines.lineCount() < 2:
            return
        top = int(self.log.document().documentLayout().blockBoundingRect(block).top() + lines.lineAt(1).y())  # 名前の行の次
        if top < bar.value():
            self._at_end = False
            bar.setValue(top)

    def consult(self):
        if self.session.process.state()!=QProcess.NotRunning:
            self.session.stopped = True
            self.session.process.kill()
        else:
            self.send(True)

    def send(self, consult=False):
        text = self.input.toPlainText().strip()
        if not text:
            return
        self.input.clear()
        if self.session.process.state()!=QProcess.NotRunning and consult:
            return
        self.submit(text,consult)
        self.input.setFocus()

    def submit(self, text, consult=False, keep=True):
        """text を、この欄から送ったのと同じに扱う。入力欄の書きかけの文には触らない。断ったら False を返す。

        keep は、断った文をこの欄に戻すか。文が送った所に残っているときは、2 か所に増やさないように False にする。"""
        self.session.post(text,"user")
        if consult and (known := chat_guide.answer(text,self.screen)):
            self.session.post("相談（編集なし）  "+known)  # 使い方は、AI の準備もモデルも無いまま、すぐに答える
            self.show_reply_start()
            return True
        return True if consult and self._setup_offered(text) else self._answer(text,consult,keep)

    def _answer(self, text, consult, keep=True):
        try:
            if consult:
                if self.screen==chat_guide.STUDIO:
                    self.session.ask(self.context(),editing=True)
                else:
                    self.session.ask(self.context())
            else:
                self.session.post(self.handler(text))
        except (ValueError,RuntimeError,OSError) as exc:
            self._refuse(text,str(exc),keep)
            return False
        return True

    def _refuse(self, text, reason, keep=True):
        self.session.post(reason)
        if keep and not self.input.toPlainText():
            # 断った文は、直して送り直せるように入力欄へ戻す。
            self.input.setPlainText(text)
            self.input.moveCursor(QTextCursor.MoveOperation.End)

    def offer_reading(self, text):
        """編集の頼み text を AI に読ませる前に、相談のモデルがまだなら、大きさを見せて聞いて True を返す。

        AI の準備がまだの PC では聞かない。その場合は、読み取れなかったことと準備の入口を、頼みの返事で伝える。"""
        from . import getting_started
        return not getting_started.needs_setup() and self._setup_offered(text,reading=True)

    def _setup_offered(self, text, reading=False):
        """AI の準備か相談のモデルがまだなら、作成と同じ窓で聞いて True を返す。済んだら、送った文の相談を続ける。

        reading は、動画を変えない相談ではなく、編集の頼みの読み取りか。"""
        from . import getting_started
        from .first_setup import Plan
        plan = Plan(writer=True)
        if not plan.items:
            return False
        sent = dict(role="user",content=text)
        def proceed():
            self.setup_ended.emit(True)
            if self.session.entries[-1:] != [sent]:
                self.session.post(text,"user")  # 準備の間に別の知らせが並んだ。相談は、最後の文への返事になる
            self._answer(text,not reading)
        def declined(reason):
            if reading:
                if reason == getting_started.MODELS_LATER.replace("作成","相談"):
                    reason = "相談用のモデルを取得しなかったため、AI には聞いていません。"
                reason = UNREAD_EDIT+"\n"+reason
            elif reason == getting_started.SETUP_LATER.replace("作成","相談"):
                # 編集画面と短編のチャットにはヘルプメニューが無いので、ここから始める方法を伝える。
                reason = "AI の準備がまだのため、相談していません。もう一度「相談」を押すと、準備を始められます。"
            self._refuse(text,reason)
            self.setup_ended.emit(False)
        words = (dict(again="「送信」",after="続けて、送った文を AI が読み取ります。") if reading else dict(again="「相談」"))
        self._setup_offer = getting_started.offer_setup(self.window(),proceed,declined,work="相談",plan=plan,
                                                        **words)
        return True


def normalized(text):
    return re.sub(r"\s+","",unicodedata.normalize("NFKC",text))


def studio_context(studio):
    c = studio.current()
    if not c:
        return "動画を追加してから変更点を送信してください。"
    return (f"{studio.timeline.currentColumn()+1}番  {Path(c.path).name}  {c.duration:.2f}秒\n"
            f"明るさ {c.brightness}  彩度 {c.saturation}  コントラスト {c.contrast}  {c.speed}倍\n"
            "例：冒頭1秒カット、字幕「朝」、少し明るく ／ 試写 ／ 元に戻す")


def told_edit(studio, text):
    """様子だけを伝えた文（色が派手すぎる）を、相談のモデルを使わずに、提案する編集の言葉に直す。読めなければ空を返す。"""
    return chat_guide.reading(text,studio.current(),bool(studio.movie.music))


def propose(studio,original,row,answer,asked=None):
    """相談の答え answer を、反映を待つ提案にする。asked は、モデルに渡した頼みの文。関係を確かめられない提案は見せない。"""
    if studio.movie is not original or studio.timeline.currentColumn()!=row or not studio.isVisible():
        return "編集対象が変わったため、提案を破棄しました。"
    obj = json.loads(re.sub(r"^```(?:json)?|```$","",answer.strip()))
    if "answer" in obj:
        # モデルは画面を知らない。頼みへの「できます」「できません」は、当たっていても裏付けが無い
        return NOT_FOUND if asked is not None else "相談（編集なし）  "+str(obj["answer"])
    command = obj.get("edit","")
    if not re.fullmatch(r"(?:(?:明るさ|音量|彩度|コントラスト)[+-]?\d+%|ノイズ軽減|モノクロ|セピア|\d+(?:\.\d+)?倍|字幕「[^」]+」)",command):
        raise ValueError
    movie,target = edit_movie(original,row,command)
    if asked is not None and not chat_guide.trusted(asked,command,original.clips[row],movie.clips[target]):
        return NOT_FOUND
    if movie==original:
        return "提案された設定はすでに適用されています。"
    studio.proposal = original,row,movie,target
    return f"{row+1}番に「{command}」を提案します。「それで」で反映、「取消」で破棄できます。"


UNREAD_EDIT = "この指示は読み取れませんでした。例：冒頭1秒カット、少し明るく、字幕「こんにちは」、書き出し"
# 読めないだけで、できないとは限らない。できることを「できない」と伝えないように書く
NOT_FOUND = UNREAD_EDIT+"\n何も変更していません。チャットで読めない直しも、画面のボタンやタブでできることがあります。"


NO_HISTORY = "対象の履歴がありません。"


def can_read():
    """読み取れない編集の頼みを、何も入れずに、いますぐ AI に読ませられるか。"""
    from . import getting_started
    from .first_setup import Plan
    return not getting_started.needs_setup() and not Plan(writer=True).items


def unreadable(s, raw):
    """編集画面 s を開く前に、頼み raw を試しに読む。AI に聞かないと読めないときは True を返す。

    値の範囲や、戻す履歴が無いことなど、AI に聞いても変わらない断りは、その文の ValueError を出す。s の動画は変えず、窓も出さない。"""
    from types import SimpleNamespace
    from .chat_commands import PICK_MUSIC
    def skip(*_args,**_options):
        return ""
    trial = SimpleNamespace(job=None,scene_seconds=getattr(s,"scene_seconds",()),movie=s.movie,timeline=s.timeline,current=s.current,undo_stack=[],redo_stack=[],
                            **dict.fromkeys(("commit","history","choose","export","motion","duplicate_clip","copy_clip",
                                             "paste_clip","generate_from_chat"),skip))
    try:
        if studio_command(trial,raw) == NO_HISTORY:
            raise ValueError(NO_HISTORY)
        return False
    except ValueError as exc:
        if str(exc) == PICK_MUSIC:
            return False  # 開いた編集画面で選ぶ物の案内なので、開く
        if str(exc).startswith("変更できませんでした"):
            return not told_edit(s,raw)
        raise


def stop_consulting(s):
    """編集画面 s の変更を考えている相談を止める。止めたら True。動画を変えない相談（「相談」ボタン）は止めない。"""
    session = getattr(getattr(s,"chat_panel",None),"session",None)
    if (session is None or session.process.state()==QProcess.NotRunning
            or not session.pending or session.pending[0] is not s):
        return False
    session.stopped = True
    session.process.kill()
    return True


_LABELS = dict(brightness="明るさ",contrast="コントラスト",saturation="彩度",denoise="ノイズ軽減",
               speed="再生速度",volume="音量",caption="字幕",position="位置",color="色",font="字幕の大きさ",effect="効果",
               fade="フェード",join="つなぎ",duration="長さ",zoom="拡大",turn="向き",glide="カメラの動き",hush="音のノイズ軽減",steady="手ぶれ補正")


def _shown(clip,key):
    """返事に書く、クリップの値。"""
    value = getattr(clip,key)
    if key=="fade" and value and clip.fade_side:
        return "始めだけ" if clip.fade_side=="in" else "終わりだけ"
    if isinstance(value,bool):
        return "オン" if value else "オフ"
    if key=="duration":
        return f"{value:.2f}秒"
    if isinstance(value,str):
        return value or "なし"
    return str(value)+("倍" if key=="speed" else "" if key=="font" else "%")


def difference(i,a,b,skip=()):
    """i 番のクリップが a から b に変わった所を、返事の 1 行にする。"""
    diff = [title+" "+_shown(b,key) for key,title in _LABELS.items() if key not in skip and _shown(a,key)!=_shown(b,key)]
    return [f"{i+1}番  "+" ・ ".join(diff)] if diff else []


def carry_out(s,orders):
    """chat_orders が読んだ頼みを、編集画面 s の動画に掛けて、変わった所を返事にする。"""
    from . import chat_orders
    before = s.movie
    if orders[0].told:
        row = s.timeline.currentColumn()
        movie = chat_orders.apply(before,row,orders)[0]
        if movie == before:
            return "これ以上は変えられません。何も変更していません。"
        s.proposal = before,row,movie,row
        return f"「{orders[0].value}」を提案します。「それで」で反映、「取消」で破棄できます。"
    start = before
    if chat_orders.names_clips(orders):
        # 場面をつないで 1 本にした動画では、「2番目の場面」がどこかを、作ったときの秒数で決める
        start = chat_orders.cut_at_scenes(before,getattr(s,"scene_seconds",()))
    movie,row,told,owners = chat_orders.apply(start,s.timeline.currentColumn(),orders)
    s.last_adjustment = None
    if movie==start:
        s.timeline.setCurrentCell(0,row)
        return "同じ設定です。"
    if len(start.clips)!=len(before.clips):
        told = [f"場面の切れ目で、{len(start.clips)} つのクリップに分けました。",*told]
    s.commit(movie,row)
    lines = [line for i,(owner,clip) in enumerate(zip(owners,movie.clips))
             for line in difference(i,start.clips[owner],clip,("duration",) if owners.count(owner)>1 else ())]
    if before.music != movie.music:
        lines.append("BGM "+(Path(movie.music).name or "なし"))
    if before.level != movie.level:
        lines.append(f"BGM 音量 {movie.level}%")
    if len(movie.clips)!=len(before.clips):
        lines.append(f"現在 {len(movie.clips)} クリップ、合わせて {sum(c.duration for c in movie.clips):.2f} 秒です。")
    return "\n".join(told+lines)


def with_cards(s, rest, cards):
    """黒い画面を足す頼みと並んだ、ほかの直し rest を先に掛ける。元に戻すときは、まとめて 1 回で戻る。"""
    from . import chat_orders, title_card
    steps,before = len(s.undo_stack),s.movie
    try:
        told = studio_command(s,rest)
    except ValueError as error:
        told = f"「{rest}」は掛けていません。{error}"
    start = chat_orders.cut_at_scenes(s.movie,getattr(s,"scene_seconds",()))
    movie,row,added = title_card.add(start,s.timeline.currentColumn(),cards)
    s.commit(movie,row)
    if s.movie is not before and len(s.undo_stack) > steps+1:
        del s.undo_stack[steps+1:]
    return told+"\n"+title_card.answer(movie,added)


def with_length(s, parts):
    """並んだ頼みを、書いた順に掛ける。どれかが掛からなければ、何も変えない。元に戻すときは、まとめて 1 回で戻る。"""
    from . import chat_orders
    from .chat_commands import asks_preview
    def clips():
        return len(chat_orders.cut_at_scenes(s.movie,getattr(s,"scene_seconds",())).clips)
    if any(asks_export(t) or asks_preview(t) or t.startswith(("続き","間を生成")) for t in map(normalized,parts[:-1])):
        raise ValueError("書き出しと生成は、ほかの直しのあとに書いてください。何も変更していません。例: 全体を10秒に収めて書き出して")
    steps,before,row,redo,last = list(s.undo_stack),s.movie,s.timeline.currentColumn(),list(s.redo_stack),getattr(s,"last_adjustment",None)
    told,first,count = [],None,clips()
    for part in parts:
        try:
            if clips() != count and re.search(r"\d番|つ目|最後の|最初の|先頭|真ん中の|前半|後半",re.sub("「[^」]*」","",part)):
                raise ValueError("前の頼みで、クリップの番号が変わります。")
            told.append(studio_command(s,part))
        except ValueError as error:
            if s.movie is not before:
                s.commit(before,row)
            s.undo_stack[:],s.redo_stack[:],s.last_adjustment = steps,redo,last
            s.update_labels()
            raise ValueError(f"「{part}」を掛けられないので、並んだ頼みも含めて、何も変更していません。1 つずつ送ってください。{error}") from None
        if first is None and s.movie is not before:
            first = s.undo_stack[-1]
    if first is not None:
        s.undo_stack[:] = [*steps,first][-100:]
    return "\n".join(told)


def studio_command(s, raw):
    if s.job:
        from .chat_commands import asks_stop
        if asks_stop(raw):
            s.job.requestInterruption()
            return "停止を要求しました。"
        raise ValueError("処理中です。完了後に送信してください。")
    from .chat_commands import GENERATE_MARK
    if GENERATE_MARK.match(raw):
        # 「生成: 」は新しい動画と決めて送る印。編集の指示として読まず、作成に回す。
        return s.generate_from_chat(raw)
    t = normalized(raw)
    if t in ("それで","それでお願い","適用","反映","お願い","取消","取り消し") and getattr(s,"proposal",None):
        original,row,movie,target = s.proposal
        s.proposal = None
        if t in ("取消","取り消し"):
            return "提案を破棄しました。"
        if s.movie is not original or s.timeline.currentColumn()!=row:
            raise ValueError("編集対象が変わりました。もう一度変更点を送ってください。")
        s.commit(movie,target)
        return "反映しました。"+studio_context(s).split("例：")[0]
    # 提案が出ているときの取り消しの言い方（やっぱりやめて、今のやめて）は、提案を断る返事として読む。
    # 提案はまだ動画に入っていないので、履歴を戻すと、提案の前に入れた変更が消える。
    from .chat_commands import asks_stop, takes_back
    if asks_stop(t) and stop_consulting(s):
        return ""
    if takes_back(t):
        if getattr(s,"proposal",None):
            s.proposal = None
            return "提案を破棄しました。"
        # 相談の AI が考えている間は、いまの頼みを断る返事として読む。履歴を戻すと、その頼みの前に入れた変更が消え、
        # 断ったはずの提案があとから届く。止めたことは、相談の終わりの処理（Conversation.finish）が返す。
        if stop_consulting(s):
            return ""
    s.proposal = None
    if t in ("取り込み","動画を追加","素材を追加"):
        s.choose()
        return studio_context(s)
    from .chat_commands import asks_preview, takes_back_all, takes_forward
    if takes_back_all(t):
        if not s.undo_stack:
            return NO_HISTORY
        steps = len(s.undo_stack)
        while s.undo_stack:
            s.history(s.undo_stack,s.redo_stack)
        return f"変更を {steps} つ、全部元に戻しました。戻しすぎたときは「やり直す」と送ってください。\n"+studio_context(s)
    if t in ("戻す","元に戻す","やり直し","やり直す") or takes_forward(t) and s.redo_stack:
        a,b = s.undo_stack,s.redo_stack
        if t.startswith("やり"):
            a,b = b,a
        if not a:
            return NO_HISTORY
        s.history(a,b)
        return studio_context(s)
    # 「今のやめて」「さっきのを取り消して」は、「元に戻す」と同じに、直前の変更を 1 段戻す。
    # クリップを全部消したあとでも戻せるよう、動画があるかを見る前に読む。
    if takes_back(t):
        if not s.undo_stack:
            return NO_HISTORY
        s.history(s.undo_stack,s.redo_stack)
        # 今の状態の行には音量や字幕が出ないので、戻したことと、戻しすぎたときの直し方を、先に書く。
        return "直前の変更を 1 つ元に戻しました。戻しすぎたときは「やり直す」と送ってください。\n"+studio_context(s)
    if not s.current():
        raise ValueError("動画を追加してください。")
    if asks_preview(t) or asks_export(t):
        s.export(asks_preview(t))
        return "処理状況は編集画面に表示します。"+("\n編集の続きを残すときは、「編集の途中を保存」を使ってください。" if "保存" in t else "")
    from . import backward, chat_orders, edit_length, edit_targets, freeze, loudness, movie_looks, scene_tone, scene_words, silence, title_card
    if silence.asks(raw):
        s.cut_silence()
        return "音の無い所を探しています。結果は、終わったら知らせます。"
    if loudness.asks(raw):
        s.even_volume()
        return "音の大きさを測っています。結果は、終わったら知らせます。"
    if scene_tone.asks(raw):
        s.even_tone()
        return "場面の明るさを測っています。結果は、終わったら知らせます。"
    if hold := freeze.read(raw):
        s.hold_picture(hold,chat_orders.cut_at_scenes(s.movie,getattr(s,"scene_seconds",())))
        return "止める所の絵を読み込んでいます。結果は、終わったら知らせます。"
    if turn := backward.read(raw):
        # 番号の無い頼みは、選んでいるクリップの全部を逆にする。場面ごとに分けると、始めの場面だけが逆になる
        s.play_backward(turn,chat_orders.cut_at_scenes(s.movie,getattr(s,"scene_seconds",())) if turn.number else None)
        return "逆再生の動画を作っています。結果は、終わったら知らせます。"
    if freeze.beside_others(raw):
        raise ValueError("絵を止める頼みは、ほかの直しと分けて送ってください。何も変更していません。例: 最後の絵を3秒止めて")
    if look := movie_looks.read(raw):
        movie,told = movie_looks.put(chat_orders.cut_at_scenes(s.movie,getattr(s,"scene_seconds",())),look)
        if movie==s.movie:
            return "同じ設定です。"
        if movie is not None:
            s.last_adjustment = None
            s.commit(movie,s.timeline.currentColumn())
            return told
    raw = edit_targets.expand(edit_advice.meant(edit_advice.slowly(raw)),len(chat_orders.cut_at_scenes(s.movie,getattr(s,"scene_seconds",())).clips))
    if words := scene_words.read(raw):
        movie,told = scene_words.put(chat_orders.cut_at_scenes(s.movie,getattr(s,"scene_seconds",())),words)
        if movie==s.movie:
            return "同じ設定です。"
        s.last_adjustment = None
        s.commit(movie,s.timeline.currentColumn())
        return told
    if (asked := title_card.read_change(raw)) and (changed := title_card.change(s.movie,s.timeline.currentColumn(),asked)):
        if changed[0]==s.movie:
            return "同じ設定です。"
        s.last_adjustment = None
        s.commit(*changed[:2])
        return changed[2]
    if apart := title_card.split(raw):
        return with_cards(s,*apart)
    if cards := title_card.read(raw):
        start = chat_orders.cut_at_scenes(s.movie,getattr(s,"scene_seconds",()))
        movie,row,added = title_card.add(start,s.timeline.currentColumn(),cards)
        s.last_adjustment = None
        s.commit(movie,row)
        return title_card.answer(movie,added)
    raw = re.sub("(ズーム(?:イン|アウト|アップ)?|拡大|縮小)し(?:ながら|つつ|てから)、?",r"\1して、",raw)
    if parts := edit_length.split(raw) or (None if chat_orders.read(raw) else edit_length.split(raw,chat_orders.newer)):
        return with_length(s,parts)
    if asked := edit_length.read(raw):
        # 番号の無い「真ん中の2秒だけ」は、つながった 1 本の動画の真ん中なので、場面に分けない
        whole = asked.kind in ("middle","hole") and not asked.number
        start = s.movie if whole else chat_orders.cut_at_scenes(s.movie,getattr(s,"scene_seconds",()))
        row = s.timeline.currentColumn()
        if changed := edit_length.apply(start,row if 0 <= row < len(start.clips) else 0,asked):
            if changed[0]==start:
                return "同じ設定です。"
            s.last_adjustment = None
            s.commit(*changed[:2])
            return changed[2]
    orders = chat_orders.read(raw)
    scenes = chat_orders.cut_at_scenes(s.movie,getattr(s,"scene_seconds",()))
    # 前半と後半に分けた組があるときは、組の片方だけを変えないように、組を知っている読み方を先に使う。
    paired = any(c.halves for c in s.movie.clips)
    if orders and (not paired and (chat_orders.fresh(orders,s.movie) or chat_orders.apart(orders) or chat_orders.beyond(orders,s.movie,s.timeline.currentColumn())) or scenes is not s.movie and chat_orders.names_clips(orders)):
        try:
            return carry_out(s,orders)
        except chat_orders.NoCaption:
            if len(orders) == 1:
                raise
            # ほかの頼みもある文は、掛けられる分を掛けて、できなかった分を返事に書く
            orders = None
    raw = chat_orders.plain_spelling(raw)
    t = normalized(raw)
    if t in ("複製","コピー","貼り付け"):
        {"複製":s.duplicate_clip,"コピー":s.copy_clip,"貼り付け":s.paste_clip}[t]()
        return studio_context(s)
    if t.startswith(("続き","間を生成","つなぎ")) and not t.startswith(("つなぎ目","つなぎめ")):  # つなぎ目が不自然、は感想
        n = bounded(int(match(r"(\d+)秒",t) or 2),1,4,"追加する秒数")
        s.motion(not t.startswith("続き"),prompt=raw,seconds=n)
        return "生成状況は編集画面で確認できます。"
    # Keep quoted captions verbatim, including spaces and digits.
    from .chat_commands import closed_quotes
    command = "".join(part if i%2 else normalized(part)
                      for i,part in enumerate(re.split('(「[^」]*」|"[^"]*")',closed_quotes(raw))))
    if t in ("もっと","もう少し","もう一度","もうちょっと") and getattr(s,"last_adjustment",None):
        command = s.last_adjustment
    from .chat_commands import asks_shrink, lacks_words, name_ends, says_dark, short_request, shrink, NO_WORDS_NOTICE
    if lacks_words(command):
        raise ValueError(NO_WORDS_NOTICE)
    # 様子だけを伝えた文（顔が暗い）には、何をしたかを返事の初めに書く。
    done = "明るくしました。\n" if says_dark(command) else ""
    command = short_request(name_ends(s.movie,command))
    # 前半と後半に別々の頼みを書いた文は、全体に掛けずに、区間で指定する言い方を、選んでいるクリップの長さで伝える。
    from .chat_commands import halves_apart, halves_notice, Halves
    halves = Halves()
    if part := chat_guide.part_notice(raw,[name for c in s.movie.clips for name in (Path(c.path).name,Path(c.path).stem)]):
        raise ValueError(part)
    if halves_apart(t):
        raise ValueError(halves_notice(s.movie,s.timeline.currentColumn(),t,halves))
    # 打ち消しの頼み（暗くするな、上げないで、明るくするのはやめて）は、逆に掛けず、何も変えない。
    # ほかの頼みが続く文（字幕は消さないで明るくして）は、打ち消しの句だけを外して、残りの頼みを読む。
    kept = "変更しない箇所が含まれているため、何も変更していません。変更する項目だけ送ってください。"
    from .chat_commands import without_kept
    wanted = without_kept(command)
    negated = wanted != command
    try:
        if re.search("変えず|変えない|そのままに",re.sub('「[^」]*」|"[^"]*"',"",closed_quotes(t))) or not wanted:
            raise ValueError(kept)
        command = wanted
        # 理由や、できるかを聞く言い方を添えた頼みは、頼みの部分だけを読む。頼みの無い文は、今までどおり相談に回す。
        from .chat_commands import request_part
        command = request_part(command)
        if re.search(r"([暗明]る?くて(?!も?(?:いい|良い)(?!感じ|雰囲気|ところ|所)|[^、。,]{0,10}(?:感じ|雰囲気)に(?!な))|見えない|見づらい|すぎる|どうすれば|どうしたら|できますか|[?？]$)",
                     re.sub('「[^」]*」|"[^"]*"',"",command)):
            raise ValueError("変更できませんでした。")
        movie,row = (shrink(s.movie,s.timeline.currentColumn(),command)
                     or edit_movie(s.movie,s.timeline.currentColumn(),command,halves))
    except ValueError as exc:
        if negated and str(exc).startswith("変更できませんでした"):
            # 残りが読めない文は、相談に回さず、打ち消しだけの文と同じに断る。
            raise ValueError(kept) from None
        if orders and (str(exc).startswith("変更できませんでした") or "への指示を読み取れなかった" in str(exc)):
            return carry_out(s,orders)
        if str(exc).startswith("変更できませんでした") and not chat_guide.answer(raw,chat_guide.STUDIO) and (advised := edit_advice.advice(raw)):
            raise ValueError(advised) from None
        if not str(exc).startswith("変更できませんでした") or not hasattr(s,"chat_panel"):
            raise
        # モデルの要らない読み取りを先に行う。AI の準備がまだの PC でも使えて、取得も待ち時間も要らない
        if s.chat_panel.session.process.state()==QProcess.NotRunning:
            if told := told_edit(s,raw):
                return propose(s,s.movie,s.timeline.currentColumn(),json.dumps(dict(edit=told)))
            if known := chat_guide.answer(raw,chat_guide.STUDIO):
                return "相談（編集なし）  "+known
        # 相談用のモデルは大きいので、断りなく取りに行かない
        if s.chat_panel.offer_reading(raw):
            return ""
        try:
            s.chat_panel.session.ask(studio_context(s),s)
        except RuntimeError as missing:
            # AI に相談できない PC でも、読み取れなかったことと、通る言い方が先に分かるようにする。
            raise ValueError(f"{UNREAD_EDIT}\n{missing}") from None
        return "編集内容をローカルAIで確認中です。まだ変更していません。"
    if re.fullmatch("(?:もっと|少し|もう少し)?(明るく|暗く|(?:音量|彩度|コントラスト)を?(?:上げ|下げ)て?)",command):
        s.last_adjustment = command
    else:
        s.last_adjustment = None
    # 掛けられなかった頼みは、掛けた分の返事のあとに必ず書く。黙っていると、全部できたように見える。
    from .chat_leftover import leftover_note
    note = "" if asks_shrink(command) else leftover_note(command)  # 縮める頼みは、文の全体を読んでいる
    if movie==s.movie:
        s.timeline.setCurrentCell(0,row)
        return "同じ設定です。"+note
    before = s.movie
    s.commit(movie,row)
    if halves.place:
        note = "\n"+halves.place+note
    if len(before.clips)!=len(movie.clips):
        changed = [f"区間を編集しました。現在 {len(movie.clips)} クリップです。"]
        # 1 つのクリップが分かれたときは、そのクリップと比べて、変わった所を書く。前後の変わっていないクリップは除く。
        old,new = before.clips,movie.clips
        head = next((i for i,(a,b) in enumerate(zip(old,new)) if a!=b),min(len(old),len(new)))
        tail = next((i for i,(a,b) in enumerate(zip(old[head:][::-1],new[head:][::-1])) if a!=b),min(len(old),len(new))-head)
        if len(old)-head-tail == 1:
            for i in range(head,len(new)-tail):
                changed += difference(i,old[head],new[i],("duration","join"))
        return "\n".join(changed)+note
    changed = []
    # BGM は動画全体の設定なので、クリップの番号を付けずに伝える。
    if before.music != movie.music:
        changed.append("BGM "+(Path(movie.music).name or "なし"))
    if before.level != movie.level:
        changed.append(f"BGM 音量 {movie.level}%")
    for i,(a,b) in enumerate(zip(before.clips,movie.clips)):
        changed += difference(i,a,b)
    if not changed:  # つなぎ目の扱いだけが変わった
        changed = ["フェードは、分ける前の始めと終わりにだけ掛かります。"]
    return done+"\n".join(changed)+note


def story_command(s, raw):
    from dataclasses import replace
    from .motion_plan import MotionPlan, new_seed
    from .story import ENGINES, Shot, scene_limit
    from PySide6.QtGui import QPixmap
    from hashlib import sha256
    t = normalized(raw)
    if s.job:
        from .chat_commands import asks_stop
        if asks_stop(raw):
            s.cancel()
            return "停止を要求しました。"
        raise ValueError("生成中です。完了後に送信してください。")
    if t in ("試写","再生") and getattr(s,"last_idle",None):
        s.play_video(s.last_idle)
        return "待機候補を再生しました。"
    scene = re.search("場面|字幕|台詞|カット",t)
    script = t in ("脚本を作る","絵コンテを作る")
    if (t.startswith(("待機","表情")) or s.only_idle and not scene and not script) and not getattr(s,"last_idle",None):
        s.brief.setPlainText(raw)
        s.portrait(from_chat=True)
        return s.status.plain()
    if getattr(s,"last_idle",None) and not scene:
        path = Path(s.last_idle)
        ref = s.reference
        try:
            digest = sha256(Path(ref).read_bytes()).hexdigest()
        except OSError:
            why = f"この動画の資料絵を開けないため、別案を作れません: {ref}\n"
            if s.only_idle and s.isVisible():
                s.brief.setPlainText(raw)  # 選び直したあと、この頼みのまま続ける
                raise ValueError(why+"「資料絵を選ぶ」で元の絵を選び直すと、続きを作れます。") from None
            raise ValueError(why+f"「{s.picture_button()}」で元の絵を選び直してから、もう一度送信してください。") from None
        plan = MotionPlan.load(path.with_suffix(".motion.json"),digest)
        if t in ("設定","今の設定"):
            return describe(plan)
        plan = acting(plan,t)
        for i in range(1,10000):
            output = path.with_name(re.sub(r"-別案\d+$","",path.stem)+f"-別案{i}.mp4")
            if not output.exists() and not output.with_suffix(".motion.json").exists():
                break
        label = describe(plan)
        def make():
            s.again = "同じ文をもう一度送ると、作り直せます。前の動画は、そのまま残っています。"
            s.run(lambda job:replace(plan,seed=new_seed()).render(ref,output,job.check,job.message.emit),
                  lambda result:s.review_idle(result,label,plan.seconds,QPixmap(ref),asked=output))
            return "別案を生成中  "+label
        if s.setup_offered(lambda:s.tell_chat(make()),from_chat=True):
            return s.status.plain()
        return make()
    if script:
        s.show_story()
        s.plan()
        return s.status.plain()
    shots = list(s.snapshot().shots)
    if t.startswith("場面追加"):
        shots.append(Shot(raw.split("場面追加",1)[1].strip(" ：:")))
        row = len(shots)-1
    else:
        row = int(match(r"(\d+)(?:番|場面|カット)",t) or s.table.currentRow()+1)-1
        if not 0 <= row < len(shots):
            if not shots:
                raise ValueError("場面がまだありません。「場面追加 海辺を歩く」のように送信すると、場面を作れます。")
            raise ValueError("場面を選択するか「場面追加 海辺を歩く」と送信してください。")
        shot = shots[row]
        changes = {}
        if words := match("「([^」]+)」",raw):
            changes["words" if re.search("字幕|台詞|セリフ",raw) else "action"] = words
        if n := match(r"(\d+)秒",t):
            engine = s.snapshot().engine
            limit = 10 if shot.source else scene_limit(engine)
            if limit < 10 and not 1 <= int(n) <= limit:
                # 生成方式による上限は、理由と次の手を添えて断る。
                raise ValueError(f"{ENGINES[engine]} の場面は {limit} 秒までです。"
                                 f"1〜{limit} 秒で指定するか、場面を分けてください。")
            changes["seconds"] = bounded(int(n),1,limit,"場面の長さ")
        if not changes:
            raise ValueError("例：2場面目の台詞を「行こう」に、4秒")
        if shot.source and "action" in changes:
            raise ValueError("既存動画の動作は変更できません。別案を生成してください。")
        shots[row] = replace(shot,**changes)
    if not shots[row].action or len(shots)>30:
        raise ValueError("場面の内容を入力してください。上限は30場面です。")
    s.set_rows(tuple(shots),row,refresh=False)
    s.set_output(None)
    done = f"{row+1}場面目を更新しました。"
    if "「チャット」を押して" in s.status.text():  # もう開いているので、前の案内を残さない
        s.status.setText(done)
    if s.only_idle:
        s.show_story()
        s.status.setText(done+"続けて送るときは「チャット」を押してください。")
    return done
