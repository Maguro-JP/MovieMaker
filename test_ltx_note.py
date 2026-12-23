"""LTX-Video 0.9.7 のモデルフォルダーを登録したときに、どちらの設定で使うかを伝える窓。"""
import json
import os
from pathlib import Path
import tempfile
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
try:
    from moviemaker.desktop import Editor, create_application
    from PySide6.QtCore import QSettings
    from PySide6.QtWidgets import QLabel, QMessageBox
except ModuleNotFoundError as exc:
    if exc.name not in ("PySide6", "PySide6.QtMultimedia", "PySide6.QtMultimediaWidgets"):
        raise
    Editor = None

from moviemaker.ltx_video import registration_note

LTX097 = ("LTXConditionPipeline", {"_class_name": "LTXVideoTransformer3DModel"})
LTX095 = ("LTXPipeline", {"_class_name": "LTXVideoTransformer3DModel"})
WAN22 = ("WanPipeline", {"_class_name": "WanTransformer3DModel", "in_channels": 48})


@unittest.skipIf(Editor is None, "Desktop UI requires PySide6")
class LtxNoteOnRegistrationTest(unittest.TestCase):
    app = None

    @classmethod
    def setUpClass(cls):
        LtxNoteOnRegistrationTest.app = LtxNoteOnRegistrationTest.app or create_application()

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.settings = QSettings(str(self.root / "editor.ini"), QSettings.Format.IniFormat)
        self.w = Editor(settings=self.settings)
        self.addCleanup(lambda: (setattr(self.w, "dirty", False), self.w.close()))
        self.w.show()
        self.app.processEvents()

    def model(self, name, kind=LTX097, where="登録"):
        """登録の判定を通る、最小の Diffusers フォルダーを置く。"""
        pipeline, transformer = kind
        folder = self.root / where / name
        for part in ("tokenizer", "scheduler", "transformer", "vae", "text_encoder"):
            (folder / part).mkdir(parents=True)
        (folder / "model_index.json").write_text(json.dumps({"_class_name": pipeline}), encoding="utf8")
        (folder / "transformer" / "config.json").write_text(json.dumps(transformer), encoding="utf8")
        for part, weight in (("transformer", "diffusion_pytorch_model"), ("vae", "diffusion_pytorch_model"),
                             ("text_encoder", "model")):
            (folder / part / f"{weight}.safetensors").write_bytes(b"weights")
        (folder / "tokenizer" / "spiece.model").write_bytes(b"vocabulary")
        (folder / "scheduler" / "scheduler_config.json").write_text("{}", encoding="utf8")
        return folder

    def register(self, folder, *args, **kwargs):
        """登録して、（結果, 会話に足された文, 出ている知らせの窓）を返す。"""
        before = len(self.w.conversation.entries)
        result = self.w._select_native_video_folder(folder, *args, **kwargs)
        self.app.processEvents()
        posted = [entry["content"] for entry in self.w.conversation.entries[before:]]
        return result, posted, [box for box in self.w.findChildren(QMessageBox) if box.isVisible()]

    def test_dev_and_distilled_folders_tell_the_setting_in_a_window(self):
        for name, setting in (("LTX-Video-0.9.7-dev", "0.9.7 dev の設定（30 ステップ）で使います。"),
                              ("LTX-Video-0.9.7-distilled", "0.9.7 distilled の設定（8 ステップ）で使います。")):
            with self.subTest(name=name):
                folder = self.model(name)
                result, posted, boxes = self.register(folder)
                self.assertTrue(result)
                # 会話に残す文は、今までどおり。
                selected = f"モデルを選択しました。LTX-Video  /  {name}"
                self.assertEqual(posted, [selected])
                self.assertEqual(len(boxes), 1)
                self.assertEqual(boxes[0].text(), selected + "\n\n" + registration_note(folder))
                self.assertIn(setting, boxes[0].text())
                self.assertIn("フォルダーの名前に distill が入っているかで見分けます（大文字と小文字は区別しません）。", boxes[0].text())
                boxes[0].close()

    def test_folder_in_the_hub_cache_is_told_by_the_repository_name(self):
        folder = self.model("abc", where="hub/models--Lightricks--LTX-Video-0.9.7-distilled/snapshots")
        _, _, boxes = self.register(folder)
        self.assertEqual(len(boxes), 1)
        self.assertIn("0.9.7 distilled の設定（8 ステップ）で使います。", boxes[0].text())

    def test_note_is_shown_whole_in_the_default_and_the_small_laptop_window(self):
        for size in ((1160, 760), (1366, 768)):
            with self.subTest(size=size):
                self.w.resize(*size)
                _, _, boxes = self.register(self.model("LTX-Video-0.9.7-distilled", where=f"幅{size[0]}"))
                label = boxes[0].findChild(QLabel, "qt_msgbox_label")
                # 文は、折り返した全部の行が入る高さで出る（欄の大きさで切らない）。
                self.assertGreaterEqual(label.height(), label.heightForWidth(label.width()))
                self.assertLessEqual(boxes[0].width(), size[0])
                self.assertLessEqual(boxes[0].height(), size[1])
                boxes[0].close()

    def test_window_does_not_stop_the_registration(self):
        """知らせの窓が出ていても、登録は最後まで進む（窓を閉じるまで待たない）。"""
        folder = self.model("LTX-Video-0.9.7-dev")
        result, _, boxes = self.register(folder)
        self.assertTrue(result)
        self.assertEqual(len(boxes), 1)
        self.assertEqual(self.w.video_backend(), ("ltx", str(folder)))
        self.assertEqual(self.settings.value("video/nativeSelected"), "native:" + str(folder))

    def test_registering_again_leaves_one_window_for_the_latest_folder(self):
        self.register(self.model("LTX-Video-0.9.7-dev"))
        _, _, boxes = self.register(self.model("LTX-Video-0.9.7-distilled"))
        self.assertEqual(len(boxes), 1)
        self.assertIn("0.9.7 distilled の設定（8 ステップ）で使います。", boxes[0].text())
        # 0.9.7 系でないモデルに替えたら、前のモデルの設定の知らせは残さない。
        _, _, boxes = self.register(self.model("LTX-Video-0.9.5", LTX095))
        self.assertEqual(boxes, [])

    def test_other_folders_get_the_same_text_as_before_and_no_window(self):
        cases = (("0.9.7 系でない LTX-Video", self.model("LTX-Video-0.9.5-distilled", LTX095), {}, "LTX-Video"),
                 ("Wan 2.2", self.model("Wan2.2-distilled", WAN22), {}, "Wan 2.2"),
                 ("取得した LTX-Video", self.model("LTX-Video-0.9.7-distilled", LTX097, "取得"),
                  dict(expected_engine="ltx", profile="ltx-0.9.5"), "LTX-Video"))
        for title, folder, how, engine in cases:
            with self.subTest(title=title):
                result, posted, boxes = self.register(folder, **how)
                self.assertTrue(result)
                self.assertEqual(posted, [f"モデルを選択しました。{engine}  /  {folder.name}"])
                self.assertEqual(boxes, [])

    def test_downloaded_model_picked_again_by_hand_gets_no_window(self):
        """取得したモデルは、名前ではなく取得の記録で設定が決まるので、選び直しても知らせない。"""
        folder = self.model("LTX-Video-0.9.7-dev", where="取得")
        self.register(folder, "ltx", profile="ltx-0.9.5")
        result, posted, boxes = self.register(folder)
        self.assertTrue(result)
        self.assertEqual(posted, ["モデルを選択しました。LTX-Video  /  LTX-Video-0.9.7-dev"])
        self.assertEqual(boxes, [])
        self.assertEqual(self.w._model_profile("ltx", str(folder)), "ltx-0.9.5")

    def test_refused_folders_get_the_same_text_as_before_and_no_window(self):
        empty = self.model("LTX-Video-0.9.7-dev", where="空")
        (empty / "vae" / "diffusion_pytorch_model.safetensors").write_bytes(b"")
        other = self.model("LTX-Video-0.9.7-distilled", ("LTXConditionPipeline", {"_class_name": "Other"}), "違う構成")
        wrong = self.model("LTX-Video-0.9.7-dev", where="違う種類")
        cases = ((empty, {}, "vae の重み diffusion_pytorch_model.safetensors が空（0 バイト）です。"
                             "モデル一式を取得し直してください。"),
                 (other, {}, "この動画モデルの構成には対応していません。"),
                 (wrong, dict(expected_engine="wan"), "選択した取得済みモデルの種類が一致しません。"),
                 (self.root / "無い", {}, "model_index.json と transformer/config.json のある Diffusers フォルダーを選んでください。"))
        for folder, how, text in cases:
            with self.subTest(text=text):
                chosen = self.w.video_mode.currentData()  # 初期値は PC の準備の状態で変わる
                result, posted, boxes = self.register(folder, **how)
                self.assertFalse(result)
                self.assertEqual(posted, [text])
                self.assertEqual(boxes, [])
                self.assertEqual(self.w.video_mode.currentData(), chosen)

    def test_nothing_is_said_while_a_movie_is_being_made(self):
        folder = self.model("LTX-Video-0.9.7-dev")
        self.w._instruction_job = object()
        try:
            result, posted, boxes = self.register(folder)
        finally:
            self.w._instruction_job = None
        self.assertEqual((result, posted, boxes), (False, [], []))


if __name__ == "__main__":
    unittest.main()
