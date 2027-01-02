"""指示画面の題材選択欄（品質・画面は現行 main の選択欄を固定する）。"""
import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from tempfile import TemporaryDirectory
import unittest

from moviemaker import fine_choice
from unittest.mock import patch

try:
    from PySide6.QtCore import QEvent, QObject, QPoint
    from PySide6.QtWidgets import QApplication, QFileDialog, QScrollArea, QWidget
    from moviemaker.instruction import Instructions, Request, size_for_subject
except ModuleNotFoundError as exc:
    if exc.name != "PySide6":
        raise
    Instructions = None


@unittest.skipIf(Instructions is None, "Desktop UI tests require PySide6")
class SubjectSizeTest(unittest.TestCase):
    def test_no_subject_keeps_canvas_size(self):
        self.assertEqual(size_for_subject((1280, 720), None), (1280, 720))

    def test_person_scales_long_side_to_profile(self):
        # person の gen_long_side は 768。画角を保ち偶数寸法になる。
        self.assertEqual(size_for_subject((1280, 720), "person"), (768, 432))
        self.assertEqual(size_for_subject((720, 1280), "person"), (432, 768))
        self.assertEqual(size_for_subject((1080, 1080), "person"), (768, 768))

    def test_unknown_subject_is_rejected_with_reason(self):
        with self.assertRaises(ValueError):
            size_for_subject((1280, 720), "scenery")


@unittest.skipIf(Instructions is None, "Desktop UI tests require PySide6")
class SubjectUiTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.ui = Instructions()
        self.ui.engine.setCurrentIndex(self.ui.engine.findData("simple"))
        self.ui.prompt.setPlainText("夕焼けの空で赤いボールが右へ進む")
        self.requests = []
        self.ui.requested.connect(self.requests.append)

    def _choose(self):
        with TemporaryDirectory() as tmp:
            target = os.path.join(tmp, "out.mp4")
            with patch.object(QFileDialog, "getSaveFileName",
                              return_value=(target, "")):
                self.ui.choose_output()
        self.assertEqual(len(self.requests), 1)
        return self.requests[0]

    def test_defaults_match_current_main(self):
        req = self._choose()
        self.assertEqual(req.size, (1280, 720))
        self.assertEqual(req.crf, 18)
        self.assertIsNone(req.subject)

    def test_person_subject_reaches_request_and_size(self):
        self.ui.subject.setCurrentIndex(self.ui.subject.findData("person"))
        req = self._choose()
        self.assertEqual(req.subject, "person")
        self.assertEqual(req.size, (768, 432))

    def test_subject_hidden_for_ai_engines(self):
        self.ui.show()
        self.ui.engine.setCurrentIndex(self.ui.engine.findData("turbo"))
        self.assertFalse(self.ui.subject.isVisible())
        self.ui.engine.setCurrentIndex(self.ui.engine.findData("simple"))
        self.assertTrue(self.ui.subject.isVisible())

    def test_request_subject_defaults_to_none(self):
        req = Request("指示", None, 3, 24, "out.mp4")
        self.assertIsNone(req.subject)

    def _pick_reference(self):
        with patch.object(QFileDialog, "getOpenFileName", return_value=("ref.png", "")):
            self.ui.choose_source()

    def test_person_shows_the_size_that_will_be_created(self):
        """「画面」の表示は選んだままなので、題材で変わったあとの大きさを、欄の下に出す。"""
        self.ui.show()
        self.assertFalse(self.ui.output_size.isVisible())
        self.ui.subject.setCurrentIndex(self.ui.subject.findData("person"))
        self.assertTrue(self.ui.output_size.isVisible())
        self.assertIn("作成する大きさ: 768 × 432", self.ui.output_size.text())
        self.assertIn("人物", self.ui.output_size.text())
        # 大きい画面も小さい画面も、長い辺が 768 になる。出した大きさは、作成に渡る大きさと同じ
        for canvas, shown in (((1920, 1080), "768 × 432"), ((320, 180), "768 × 432"),
                              ((720, 1280), "432 × 768"), ((320, 320), "768 × 768")):
            with self.subTest(canvas=canvas):
                self.assertTrue(self.ui.select_canvas(canvas))
                self.assertIn(f"作成する大きさ: {shown}", self.ui.output_size.text())
                self.requests.clear()
                width, height = self._choose().size
                self.assertEqual(f"{width} × {height}", shown)
        self.ui.subject.setCurrentIndex(self.ui.subject.findData(None))
        self.assertFalse(self.ui.output_size.isVisible())

    def test_created_size_is_shown_only_while_the_subject_takes_effect(self):
        self.ui.show()
        self.ui.subject.setCurrentIndex(self.ui.subject.findData("person"))
        self.ui.engine.setCurrentIndex(self.ui.engine.findData("wan"))
        self.assertFalse(self.ui.output_size.isVisible())
        self.ui.engine.setCurrentIndex(self.ui.engine.findData("simple"))
        self.assertTrue(self.ui.output_size.isVisible())
        self._pick_reference()
        self.assertFalse(self.ui.output_size.isVisible())

    def test_tooltip_tells_the_size_in_the_words_on_the_screen(self):
        tip = self.ui.subject.toolTip()
        for word in ("画面", "長い辺が 768", "768 × 432", "絵の内容は変わりません", "元絵"):
            self.assertIn(word, tip)
        for word in ("生成サイズ", "長辺", "プロファイル"):
            self.assertNotIn(word, tip)

    def test_reference_image_clears_the_subject(self):
        """元絵があるときは題材が効かないので、欄の表示も、作成の依頼も「指定なし」にする。"""
        self.ui.subject.setCurrentIndex(self.ui.subject.findData("person"))
        self._pick_reference()
        self.assertEqual(self.ui.subject.currentText(), "指定なし")
        self.assertFalse(self.ui.subject.isEnabled())
        req = self._choose()
        self.assertIsNone(req.subject)
        self.assertEqual(req.size, (1280, 720))
        self.assertEqual(req.source, "ref.png")

    def test_subject_comes_back_when_the_reference_image_is_dropped(self):
        """「画面」と同じく、元絵を外したら、前に選んでいた題材に戻す。"""
        self.ui.subject.setCurrentIndex(self.ui.subject.findData("person"))
        self._pick_reference()
        self._pick_reference()  # 元絵を選び直しても、覚えた題材を失わない
        self.ui.engine.setCurrentIndex(self.ui.engine.findData("turbo"))
        self.ui.engine.setCurrentIndex(self.ui.engine.findData("simple"))
        self.assertEqual(self.ui.subject.currentText(), "指定なし")
        self.ui.drop_source()
        self.assertEqual(self.ui.subject.currentText(), "人物")
        self.assertTrue(self.ui.subject.isEnabled())
        req = self._choose()
        self.assertEqual(req.subject, "person")
        self.assertEqual(req.size, (768, 432))

    def test_no_subject_stays_none_through_a_reference_image(self):
        self._pick_reference()
        self.ui.drop_source()
        self.assertEqual(self.ui.subject.currentText(), "指定なし")
        self.assertTrue(self.ui.subject.isEnabled())
        self.assertIsNone(self._choose().subject)

    def test_fields_return_to_the_request_of_the_project(self):
        """B-148: 開き直したプロジェクトの指示を欄に戻す。そのまま作成すると、前と同じ依頼になる。"""
        for want in (Request("夜の人", None, 6, 30, "old.mp4", size=(768, 432), crf=23, subject="person"),
                     Request("縦の人", None, 2, 12, "old.mp4", size=(432, 768), subject="person"),
                     Request("海辺のボール", None, 3, 24, "old.mp4", size=(1080, 1080)),
                     Request("灯台の波", None, 4, 24, "old.mp4", size=(1280, 720), engine="turbo", seed=7, motion=1.1),
                     Request("灯台の波", None, 5, 24, "old.mp4", size=(640, 360), engine="wan14", seed=9)):
            with self.subTest(want=want):
                self.ui.restore_request(want)
                self.requests.clear()
                got = self._choose()
                for name in ("prompt", "source", "seconds", "fps", "size", "crf", "engine", "subject"):
                    self.assertEqual(getattr(got, name), getattr(want, name), name)
                if want.engine != "simple":
                    self.assertEqual(got.seed, want.seed)
                if want.engine == "turbo":
                    self.assertEqual((got.motion, got.density), (want.motion, want.density))

    def test_a_request_with_many_pictures_of_an_older_version_returns_as_the_picture_of_now(self):
        """前の版の「滑らか・毎秒 4 枚」は、選択肢に無い。空の欄や下書きにせず、「きれいな絵」に戻す。"""
        self.ui.restore_request(Request("灯台の波", None, 4, 24, "old.mp4", size=(1280, 720), engine="turbo", density=8))
        self.assertEqual(self.ui.density.currentData(), fine_choice.FINE)

    def test_reference_image_returns_with_the_request(self):
        with TemporaryDirectory() as tmp:
            source = os.path.join(tmp, "元絵.png")
            with open(source, "wb") as out:
                out.write(b"png")
            self.ui.subject.setCurrentIndex(self.ui.subject.findData("person"))
            self.ui.restore_request(Request("寄る", source, 4, 24, "old.mp4", size=(1280, 720)))
            self.assertEqual(self.ui.source_name.text(), "元絵.png")
            got = self._choose()
            self.assertEqual((got.prompt, got.source, got.subject), ("寄る", source, None))
            # 元絵の無い依頼を開いたら、前の元絵を残さない
            self.ui.restore_request(Request("夜のボール", None, 3, 24, "old.mp4", size=(320, 180)))
            self.requests.clear()
            got = self._choose()
            self.assertEqual((got.prompt, got.source, got.size), ("夜のボール", None, (320, 180)))

    def test_the_fields_of_the_last_project_do_not_stay(self):
        """新規や、別のプロジェクトを開くと、前のプロジェクトの指示と元絵を残さない。書き換えた欄は残す。"""
        with TemporaryDirectory() as tmp:
            source = os.path.join(tmp, "元絵.png")
            with open(source, "wb") as out:
                out.write(b"png")
            own = self.ui._state()
            opened = Request("寄る", source, 6, 12, "old.mp4", size=(1280, 720))
            self.ui.restore_request(opened)
            self.ui.release_request()
            self.assertEqual(self.ui._state(), own)
            self.ui.release_request()  # 2 回続けて呼んでも変わらない
            self.assertEqual(self.ui._state(), own)
            self.ui.restore_request(opened)
            self.ui.prompt.setPlainText("書き換えた指示")
            self.ui.release_request()
            self.assertEqual(self.ui._state(), {**own, "prompt": "書き換えた指示"})

    def test_only_the_changed_fields_stay(self):
        """長さだけを変えたあとでも、前のプロジェクトの指示文と元絵は残さない。"""
        with TemporaryDirectory() as tmp:
            source = os.path.join(tmp, "元絵.png")
            with open(source, "wb") as out:
                out.write(b"png")
            self.ui.prompt.setPlainText("自分の文")
            own = self.ui._state()
            self.assertTrue(self.ui.restore_request(Request("寄る", source, 6, 12, "old.mp4", size=(1280, 720))))
            self.ui.seconds.setValue(2)
            self.ui.release_request()
            self.assertEqual(self.ui._state(), {**own, "seconds": 2})

    def test_a_draft_with_a_reference_keeps_its_size_and_subject(self):
        """元絵のある書きかけに戻したあと、元絵を外すと、選んでいた画面と題材に戻る。"""
        with TemporaryDirectory() as tmp:
            source = os.path.join(tmp, "元絵.png")
            with open(source, "wb") as out:
                out.write(b"png")
            self.ui.subject.setCurrentIndex(self.ui.subject.findData("person"))
            self.ui.canvas.setCurrentIndex([self.ui.canvas.itemData(i) for i in range(self.ui.canvas.count())].index((1080, 1080)))
            self.ui._use_source(source)
            own = self.ui._state()
            self.ui.restore_request(Request("夜のボール", None, 3, 24, "old.mp4", size=(320, 180)))
            self.ui.release_request()
            self.assertEqual(self.ui._state(), own)
            self.ui.restore_request(Request("寄る", source, 6, 12, "old.mp4", size=(1280, 720)))
            self.ui.drop_source()  # 開いた物の元絵を外しただけなら、書きかけの元絵は戻る
            self.ui.release_request()
            self.assertEqual(self.ui._state(), own)
            self.ui.drop_source()
            self.assertEqual((self.ui.canvas.currentData(), self.ui.subject.currentData()), ((1080, 1080), "person"))

    def test_fields_stay_when_the_request_cannot_be_shown(self):
        """この画面で作れない依頼（資料絵の動画、無くなった元絵）では、書きかけの指示を変えない。"""
        for request in (Request("手を振る", None, 4, 24, "old.mp4", engine="wan22", reference="a.png"),
                        Request("寄る", os.path.join("無い", "元絵.png"), 4, 24, "old.mp4")):
            with self.subTest(engine=request.engine):
                self.ui.restore_request(request)
                self.assertEqual(self._choose().prompt, "夕焼けの空で赤いボールが右へ進む")
                self.requests.clear()


@unittest.skipIf(Instructions is None, "Desktop UI tests require PySide6")
class SubjectRowTest(unittest.TestCase):
    """題材の欄を足しても、「指示」タブの行を増やさない（文字の大きさに頼らず、並びで確かめる）。

    短い欄は、中身が切れない幅があるときに、2 つずつ横に並ぶ。どの PC の文字でも並ぶ広い幅と、
    どの PC の文字でも並ばない細い幅で確かめる。
    """

    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.ui = Instructions()
        self.addCleanup(self.ui.close)
        self.ui.resize(1200, 620)
        self.ui.show()

    def _engine(self, name):
        self.ui.engine.setCurrentIndex(self.ui.engine.findData(name))
        self.app.processEvents()

    def _middle(self, widget):
        return widget.mapTo(self.ui, QPoint(0, 0)).y() + widget.height() // 2

    def _same_row(self, left, right):
        self.assertTrue(left.isVisible() and right.isVisible())
        self.assertLessEqual(abs(self._middle(left) - self._middle(right)), 2)
        self.assertLess(left.mapTo(self.ui, QPoint(0, 0)).x() + left.width(),
                        right.mapTo(self.ui, QPoint(0, 0)).x() + 1)

    def _rows(self):
        fields = (self.ui.seconds, self.ui.fps, self.ui.canvas, self.ui.quality, self.ui.subject,
                  self.ui.seed, self.ui.motion, self.ui.density)
        middles = sorted(self._middle(field) for field in fields if field.isVisible())
        return 1 + sum(1 for above, below in zip(middles, middles[1:]) if below - above > 4)

    def test_fields_sit_side_by_side(self):
        self._engine("simple")
        self._same_row(self.ui.seconds, self.ui.fps)
        self._same_row(self.ui.quality, self.ui.subject)
        self._same_row(self.ui.subject_label, self.ui.subject)
        self.assertEqual(self._rows(), 3)
        self._engine("wan")
        self._same_row(self.ui.seconds, self.ui.fps)
        self._same_row(self.ui.quality, self.ui.seed)
        self._same_row(self.ui.seed_label, self.ui.seed)
        self.assertEqual(self._rows(), 3)
        self._engine("turbo")
        self._same_row(self.ui.quality, self.ui.seed)
        self._same_row(self.ui.motion, self.ui.density)
        self._same_row(self.ui.density_label, self.ui.density)
        self.assertEqual(self._rows(), 4)

    def test_subject_field_adds_no_height(self):
        self._engine("simple")
        contents = self.ui.findChild(QScrollArea).widget()
        with_subject = contents.heightForWidth(contents.width())
        self.ui.subject.hide()
        self.ui.subject_label.hide()
        self.app.processEvents()
        self.assertEqual(with_subject, contents.heightForWidth(contents.width()))

    def test_narrow_panel_puts_one_field_on_each_row(self):
        """パネルを細くしたときは、1 行に 1 つに戻す（横に並べた欄が右にはみ出して、端が切れる形にしない）。"""
        scroll = self.ui.findChild(QScrollArea)
        for name, side_by_side, one_each in (("simple", 3, 5), ("turbo", 4, 7), ("wan", 3, 5)):
            with self.subTest(engine=name):
                self._engine(name)
                for width in range(1200, 100, -25):
                    self.ui.resize(width, 620)
                    self.app.processEvents()
                    if self._rows() == side_by_side:
                        self.assertLessEqual(scroll.widget().width(), scroll.viewport().width(), width)
                self.assertEqual(self._rows(), one_each)
                self.ui.resize(1200, 620)
                self.app.processEvents()
                self.assertEqual(self._rows(), side_by_side)


@unittest.skipIf(Instructions is None, "Desktop UI tests require PySide6")
class BuildTest(unittest.TestCase):
    """作っている途中の部品を、親の無い単独の窓として表示しない（起動のときに、小さな窓がちらつく）。"""

    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_no_field_is_shown_as_its_own_window_while_building(self):
        class Watch(QObject):
            def __init__(self):
                super().__init__()
                self.shown = []

            def eventFilter(self, obj, event):
                if event.type() == QEvent.Type.Show and isinstance(obj, QWidget) and obj.isWindow():
                    self.shown.append(f"{type(obj).__name__} {obj.accessibleName()}".strip())
                return False

        for ready, engine in ((False, "simple"), (True, "wan14")):
            with self.subTest(engine=engine):
                watch = Watch()
                self.app.installEventFilter(watch)
                try:
                    with patch("moviemaker.getting_started.gpu_ready", return_value=(ready, "")), \
                            patch("moviemaker.getting_started.can_draw", return_value=False), \
                            patch("moviemaker.first_setup.model_ready", return_value=True):
                        ui = Instructions()
                finally:
                    self.app.removeEventFilter(watch)
                self.assertEqual(ui.engine.currentData(), engine)
                self.assertEqual(watch.shown, [])
                ui.deleteLater()


if __name__ == "__main__":
    unittest.main()
