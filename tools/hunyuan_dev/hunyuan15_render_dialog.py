"""Explicit render entry for the standalone Dev panel; no download on open."""
from pathlib import Path
from PySide6.QtCore import QThread, Signal
from PySide6.QtWidgets import (QComboBox, QDialog, QFileDialog, QFormLayout, QHBoxLayout,
                              QLabel, QLineEdit, QPlainTextEdit, QPushButton, QVBoxLayout)
from hunyuan15_managed_render import render, RenderError
from hunyuan15_snapshot_verify import check_snapshot_presence


class SnapshotCheck(QThread):
    result=Signal(bool)
    def __init__(self,owner,check,mode):
        super().__init__(owner)
        self.check,self.mode=check,mode
    def run(self):
        try:
            self.check(self.mode)
        except Exception:
            self.result.emit(False)
        else:
            self.result.emit(True)


class RenderJob(QThread):
    result=Signal(bool,str)
    def __init__(self,owner,run,req,output):
        super().__init__(owner)
        self.run_render,self.req,self.output=run,req,output
    def run(self):
        try:
            count=self.run_render(self.req,self.output)
            self.result.emit(True,f"{count}フレームの動画を保存しました。\n{self.output}")
        except RenderError as exc:
            self.result.emit(False,str(exc))
        except Exception:
            self.result.emit(False,"動画生成を完了できませんでした。")


class RenderDialog(QDialog):
    def __init__(self,run,parent=None,*,check_model=None):
        super().__init__(parent)
        self.runner=run
        self.job=None
        self.check_model=check_model
        self.model_job=None
        self.model_present=None
        self.setWindowTitle("MovieMaker Dev | HunyuanVideo 1.5 動画生成")
        layout=QVBoxLayout(self)
        form=QFormLayout()
        layout.addLayout(form)
        self.mode=QComboBox()
        self.mode.addItem("文章から動画","text")
        self.mode.addItem("画像から動画","image")
        self.prompt=QPlainTextEdit()
        self.image=QLineEdit()
        self.output=QLineEdit()
        self.pick_image=QPushButton("参照…")
        self.pick_output=QPushButton("保存先…")
        self.submit=QPushButton("動画を生成")
        self.state=QLabel("取得済みの専用モデルを使います。この画面では自動取得しません。")
        self.state.setWordWrap(True)
        form.addRow("入力",self.mode)
        form.addRow("指示",self.prompt)
        def row(edit,button):
            box=QHBoxLayout()
            box.addWidget(edit); box.addWidget(button)
            return box
        form.addRow("元絵",row(self.image,self.pick_image))
        form.addRow("MP4",row(self.output,self.pick_output))
        self.model_state=QLabel()
        self.model_state.setWordWrap(True)
        self.recheck=QPushButton("モデルの状態を再確認")
        layout.addWidget(self.model_state)
        layout.addWidget(self.recheck)
        layout.addWidget(self.submit)
        self.model_state.setVisible(check_model is not None)
        self.recheck.setVisible(check_model is not None)
        layout.addWidget(self.state)
        self.mode.currentIndexChanged.connect(self.check_selected_model)
        self.recheck.clicked.connect(self.check_selected_model)
        self.submit.clicked.connect(self.start)
        self.pick_image.clicked.connect(self.ask_image)
        self.pick_output.clicked.connect(self.ask_output)
        self.check_selected_model()

    def ask_image(self):
        file,_=QFileDialog.getOpenFileName(self,"元絵を選ぶ","","画像 (*.png *.jpg *.jpeg *.webp)")
        if file: self.image.setText(file)

    def ask_output(self):
        file,_=QFileDialog.getSaveFileName(self,"動画の保存先","","動画 (*.mp4)")
        if file: self.output.setText(file if Path(file).suffix else file+".mp4")

    def check_selected_model(self):
        if self.check_model is None or self.job is not None or self.model_job is not None:
            self.sync_controls()
            return
        self.model_present=None
        self.model_state.setText("選択したモデルのファイルを確認しています…")
        self.model_job=SnapshotCheck(self,self.check_model,self.mode.currentData())
        self.model_job.result.connect(self.model_result)
        self.model_job.finished.connect(self.model_finished)
        self.sync_controls()
        self.model_job.start()

    def model_result(self,ok):
        self.model_present=ok
        self.model_state.setText("モデルのファイルが揃っています。生成時に内容を照合します。" if ok else
                                 "モデルが未取得、またはファイルに不足があります。Devの「モデル管理」で確認してください。")

    def model_finished(self):
        job,self.model_job=self.model_job,None
        job.deleteLater()
        self.sync_controls()

    def sync_controls(self):
        idle=self.job is None
        checking=self.model_job is not None
        image=idle and self.mode.currentData()=="image"
        for w in (self.mode,self.recheck): w.setEnabled(idle and not checking)
        for w in (self.prompt,self.output,self.pick_output): w.setEnabled(idle)
        self.submit.setEnabled(idle and not checking and (self.check_model is None or self.model_present is True))
        for w in (self.image,self.pick_image): w.setEnabled(image)

    def start(self):
        if self.job is not None or self.model_job is not None or (self.check_model is not None and self.model_present is not True): return
        mode=self.mode.currentData()
        prompt=self.prompt.toPlainText().strip()
        path=Path(self.output.text().strip())
        if not prompt or len(prompt)>12000:
            self.state.setText("指示を1〜12,000文字で入力してください。"); return
        if not path.is_absolute() or path.suffix.lower()!=".mp4" or not path.parent.is_dir() or path.exists():
            self.state.setText("既存ファイルと異なるMP4の保存先を指定してください。"); return
        req={"mode":mode,"prompt":prompt}
        if mode=="image":
            infile=Path(self.image.text().strip())
            if not infile.is_absolute() or not infile.is_file():
                self.state.setText("元絵の画像を選んでください。"); return
            req["image"]=str(infile)
        self.job=RenderJob(self,self.runner,req,path)
        self.job.result.connect(self.show_result)
        self.job.finished.connect(self.job_finished)
        self.sync_controls()
        self.state.setText("専用環境、モデル、動画出力を順に確認しています。")
        self.job.start()

    def show_result(self,ok,message):
        self.state.setText(message)

    def job_finished(self):
        job,self.job=self.job,None
        job.deleteLater()
        self.sync_controls()

    def reject(self):
        if self.job is None and self.model_job is None: super().reject()

    def closeEvent(self,event):
        if self.job is not None or self.model_job is not None: event.ignore()
        else: super().closeEvent(event)


def render_dialog(root, ffmpeg, ffprobe, parent, *, check_runtime=None):
    cache=Path(root)/"models"
    def run(req,path):
        frames,fps,size=(61,15,(832,480)) if req["mode"]=="text" else (121,24,None)
        return render(root,{**req,"cache":str(cache),"ffmpeg":str(ffmpeg)},path,ffprobe,
                      expected_frames=frames,expected_fps=fps,expected_size=size,
                      **({"_check":check_runtime} if check_runtime is not None else {}))
    return RenderDialog(run,parent,check_model=lambda mode:check_snapshot_presence(cache,mode))
