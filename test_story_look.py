"""短編の AI 作画は、どの場面の絵も、1 つ目の場面の絵を見本にして描くこと。

場面ごとに文章だけから描くと、場面が替わるたびに、登場人物の見た目と画風が替わる。
見本を替えると、できている場面まで全部を作り直すことになるので、1 つ目の場面を書き直しても、見本は前のままにする。
"""
from dataclasses import replace
import json
import os
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QSettings  # noqa: E402
from PySide6.QtWidgets import QMessageBox, QPushButton  # noqa: E402

from moviemaker import cleanup, story  # noqa: E402
from moviemaker.desktop import Editor, create_application  # noqa: E402
from moviemaker.story import ENGINES, Shot, Story, blended_path, content, in_both, key, made_before, made_path, sample_of, settled_looks, visual_path, visual_prompt  # noqa: E402
from moviemaker.story_view import StoryView  # noqa: E402

SHOTS = (Shot("黒猫が路地裏を歩く"), Shot("黒猫が水たまりをのぞく"), Shot("黒猫が屋根で眠る", seconds=3))
DRAWN = ("turbo", "standard", "fine")


def cat(**more):
    return Story("黒猫の話", SHOTS, cast="黒猫", style="雨の降る東京、アニメ調", engine=more.pop("engine", "fine"), seed=41, **more)


def former(made, shot):
    """1.8.10 までの版が、場面の映像に付けた名前。"""
    digest = key(visual_prompt(made, shot), made.engine, made.seed, shot.take, shot.seconds)
    return f"scene-{key(digest, 'rife1') if made.engine in ('turbo', 'standard') else digest}.mp4"


class SampleTest(unittest.TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory()))

    def asked(self, made, at):
        """場面 at を作るときに、絵を描く処理へ渡る依頼。"""
        with patch.object(story, "generate", side_effect=RuntimeError("ここまで")) as draw, \
                patch.object(story.fine_choice, "ready", return_value=True), self.assertRaisesRegex(RuntimeError, "ここまで"):
            story.visual(made, made.shots[at], self.folder, lambda: None, lambda _text: None)
        return draw.call_args.args[0]

    def test_every_scene_has_the_first_one_as_its_sample(self):
        for engine in DRAWN:
            with self.subTest(engine):
                made = cat(engine=engine)
                if engine in story.GONE_ENGINES:
                    with patch.object(story, "generate") as draw:
                        with self.assertRaisesRegex(ValueError, "旧生成モデル"):
                            story.visual(made, made.shots[0], self.folder, lambda: None, lambda _: None)
                        draw.assert_not_called()
                    # 旧脚本は自動移行せず、明示的に現行方式へ替えたときだけ作る。
                    made = replace(made, engine="fine")
                for at in range(3):
                    asked = self.asked(made, at)
                    self.assertEqual(asked.sample, ("黒猫が路地裏を歩く。黒猫。雨の降る東京、アニメ調", 41))
                    self.assertEqual(asked.seed, 41)
                self.assertEqual(self.asked(made, 0).prompt, sample_of(made)[0])

    def test_movie_models_start_every_scene_from_a_picture_like_the_first(self):
        """文章だけで場面ごとに作ると、場面が替わるたびに別の人と場所になる。最初のコマの絵を、どれも 1 つ目の場面の絵に合わせる。"""
        for engine in set(ENGINES) - set(DRAWN):
            with self.subTest(engine):
                made = cat(engine=engine)
                self.assertEqual({self.asked(made, at).sample for at in range(3)}, {sample_of(cat())})
                # 資料絵を選んだ人の場面は、その絵から始める
                self.assertEqual(sample_of(replace(made, reference="猫.png")), ())

    def test_a_scene_from_a_file_is_not_a_sample(self):
        made = cat()
        self.assertEqual(sample_of(replace(made, shots=(replace(SHOTS[0], source="旅.mp4"), *SHOTS[1:])))[0],
                         "黒猫が水たまりをのぞく。黒猫。雨の降る東京、アニメ調")
        self.assertEqual(sample_of(replace(made, shots=(replace(SHOTS[0], source="旅.mp4"),))), ())
        self.assertEqual(sample_of(replace(made, shots=())), ())

    def test_another_take_keeps_the_sample(self):
        made = cat()
        again = replace(made, shots=(SHOTS[0], replace(SHOTS[1], take=1), SHOTS[2]))
        asked = self.asked(again, 1)
        self.assertEqual((asked.sample, asked.seed), (self.asked(made, 1).sample, 42))


class CastTest(unittest.TestCase):
    """場面に出ない人や動物の語を、その場面の指示に入れない。入れると、服や色が、出ている人に移る。"""

    def words(self, cast, action):
        return visual_prompt(Story("話", (Shot(action),), cast=cast, style=""), Shot(action)).removeprefix(action + "。")

    def test_only_the_one_in_the_scene_is_drawn(self):
        cast = "銀の鎧の騎士、赤い竜"
        self.assertEqual(self.words(cast, "騎士が城の門に立つ"), "銀の鎧の騎士")
        self.assertEqual(self.words(cast, "竜が空を飛ぶ"), "赤い竜")
        self.assertEqual(self.words(cast, "騎士が竜と戦う"), cast)
        self.assertEqual(self.words("黒猫、赤いドレスの少女", "猫が路地裏を歩く"), "黒猫")
        self.assertEqual(self.words("白いうさぎ、お母さん", "お母さんが手を振る"), "お母さん")

    def test_every_kind_of_person_and_animal_is_known(self):
        """「女性」や「画家」が人に数えられず、出ていない場面でも、その服が竜に移っていた。"""
        for look, who in (("緑のコートの", "女性"), ("黒いスーツの", "男性"), ("白衣の", "画家"), ("制服の", "生徒"), ("白いドレスの", "花嫁"), ("赤い服の", "アイドル"),
                          ("黄色いユニフォームの", "選手"), ("青い帽子の", "シェフ"), ("白い", "リス"), ("大きな", "ゾウ"), ("茶色い", "ウマ")):
            with self.subTest(who):
                self.assertEqual(self.words(f"{look}{who}、赤い竜", "竜が空を飛ぶ"), "赤い竜")
                self.assertEqual(self.words(f"{look}{who}、赤い竜", f"{who}が空を見る"), look + who)
        for thing in ("大きな家", "青いカメラ", "赤いトラック", "イギリスの街"):
            with self.subTest(thing):
                self.assertEqual(self.words(f"{thing}、赤い竜", "竜が空を飛ぶ"), f"{thing}、赤い竜")
        for action in ("カメラが竜に寄る", "竜が神社の上を飛ぶ", "竜が王国を見下ろす"):  # カメ、神、王ではない
            self.assertEqual(self.words("銀の鎧の騎士、赤い竜", action), "赤い竜")
        for action in ("竜が人々を見下ろす", "竜が子供達を乗せる", "竜が王と話す"):
            self.assertEqual(self.words("銀の鎧の騎士、赤い竜", action), "銀の鎧の騎士、赤い竜")

    def test_the_ones_in_both_scenes_are_named(self):
        """見本と場面のどちらにも出る人と動物。見本にいない者を「見本と同じ」と言うと、いない者を見本に探す。"""
        for look, scene, both in (("少年が自転車で坂道を下る、実写風", "少年が砂浜に座る、実写風", ["少年"]),
                                  ("女性が花屋の前に立つ。緑のコートの女性", "女性が本を読む。緑のコートの女性", ["女性"]),
                                  ("少女と犬が海辺を歩く", "少女が犬と走る", ["少女", "犬"]), ("少女が歩く", "犬が走る", []),
                                  ("黒猫が路地裏を歩く", "猫が眠る", ["猫"]), ("女の子が遊ぶ", "女の子が眠る", ["女の子"]),
                                  ("二人の侍が戦う", "二人の侍が礼をする", ["侍"]), ("一人で歩く", "一人で座る", []), ("海に夕日が沈む", "森に雪が降る", []),
                                  ("子供たちが走る", "子供たちが笑う", ["子供たち"]), ("桃太郎が森を歩く", "桃太郎が鬼と戦う", ["桃太郎"]), ("織田信長が馬に乗る", "信長が城に立つ", ["信長"]), ("人形が並ぶ", "人形が動く", [])):
            with self.subTest(look, scene=scene):
                self.assertEqual(in_both(look, scene), both)

    def test_everyone_stays_when_the_text_does_not_tell_who(self):
        cast = "黒猫、赤いドレスの少女"
        for action in ("雨が上がる", "夕日の中を歩く", "二人で帰る", "黒猫と彼女が歩く", "女の子が黒猫を抱く", "黒猫が人に出会う", "みんなで黒猫を探す"):
            self.assertEqual(self.words(cast, action), cast, action)

    def test_clothes_go_with_the_one_who_wears_them(self):
        self.assertEqual(self.words("少女、赤いドレス、黒猫", "黒猫が眠る"), "黒猫")
        self.assertEqual(self.words("少女、赤いドレス、黒猫、金の首輪", "少女が歌う"), "少女、赤いドレス")
        # だれの服か分からない語は、外さない
        self.assertEqual(self.words("少女、黒猫、赤いドレス", "少女が歌う"), "少女、赤いドレス")
        self.assertEqual(self.words("少女、黒猫、赤いドレス", "黒猫が眠る"), "黒猫、赤いドレス")

    def test_words_that_are_not_people_always_stay(self):
        for cast, action in (("ミナ、赤いマント、長い黒髪", "ミナが歩く"), ("少女、赤い帽子", "帽子が飛ぶ"), ("少年、自転車", "自転車が倒れる"), ("少女", "黒猫が歩く")):
            self.assertEqual(self.words(cast, action), cast, action)

    def test_scenes_made_with_everyone_are_still_used(self):
        """動画モデルの場面は、1 つに何時間もかかる。指示の語が減っても、できている場面を作り直させない。"""
        folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        (folder / "素材").mkdir()
        made = Story("話", (Shot("騎士が立つ"), Shot("竜が飛ぶ", seconds=4)), cast="銀の鎧の騎士、赤い竜", style="中世の城", engine="wan14i", seed=41)
        kept = folder / "素材" / f"scene-{key('竜が飛ぶ。銀の鎧の騎士、赤い竜。中世の城', 'wan14i', 41, 0, 4)}.mp4"
        kept.write_bytes(b"video")
        self.assertNotEqual(made_path(made, made.shots[1], folder), kept)
        self.assertEqual(visual_path(made, made.shots[1], folder), kept)
        self.assertEqual(made_before(made, folder), [2], "文章だけで作った場面は、今の作り方（見本に合わせた絵から動かす）で作り直すと、人と場所がそろう。")


class NameTest(unittest.TestCase):
    """場面の映像の名前。作り方が同じ物は使い回し、違う物は混ぜない。"""

    def setUp(self):
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        (self.folder / "素材").mkdir()

    def write(self, name):
        path = self.folder / "素材" / name
        path.write_bytes(b"video")
        return path

    def test_the_first_scene_keeps_its_name(self):
        """見本その物の場面は、見本を使わない頃と同じ絵になる。"""
        for engine in DRAWN:
            made = cat(engine=engine)
            self.assertEqual(made_path(made, SHOTS[0], self.folder).name, former(made, SHOTS[0]))
            for shot in (*SHOTS[1:], replace(SHOTS[0], take=1), replace(SHOTS[0], action="黒猫が走る")):
                self.assertNotEqual(made_path(made, shot, self.folder).name, former(made, shot), (engine, shot))

    def test_scenes_of_the_version_before_are_still_used(self):
        """前の版で作った短編を開いたときに、できていた場面を失わせない。"""
        for engine in DRAWN:
            made = cat(engine=engine)
            kept = self.write(former(made, SHOTS[1]))
            self.assertEqual(visual_path(made, SHOTS[1], self.folder), kept)
            self.assertEqual(story.visual(made, SHOTS[1], self.folder, lambda: None, lambda _text: None), kept)
            # 長さだけが違う場面の映像は、使わない
            self.assertEqual(visual_path(made, replace(SHOTS[1], seconds=7), self.folder), made_path(made, replace(SHOTS[1], seconds=7), self.folder))
            self.write(former(made, SHOTS[0]))
            self.assertEqual(story.made_before(made, self.folder), [2], "1 つ目の場面は、見本その物なので、そろっています。")
            new = self.write(made_path(made, SHOTS[1], self.folder).name)
            self.assertEqual(visual_path(made, SHOTS[1], self.folder), new)  # 見本のある映像ができたら、そちらを使う
            self.assertEqual(story.made_before(made, self.folder), [])

    def test_scenes_drawn_in_place_of_the_fine_ones_are_still_used(self):
        made = cat(engine="fine")
        kept = self.write(blended_path(Path(former(made, SHOTS[2]))).name)
        self.assertEqual(visual_path(made, SHOTS[2], self.folder), kept)

    def test_scenes_of_the_engine_before_are_still_used(self):
        """下書きで作ってから標準に替えた短編は、前の生成モデルの記録から映像を探す。記録は、どちらの名前でも読む。"""
        for name in (former(cat(engine="turbo"), SHOTS[1]), made_path(cat(engine="turbo"), SHOTS[1], self.folder).name):
            kept = self.write(name)
            shot = replace(SHOTS[1], made=story.Made("turbo", str(kept), ""))
            self.assertTrue(story.usable(cat(), shot, self.folder), name)
            self.assertEqual(visual_path(cat(), shot, self.folder), kept)

    def test_rewriting_the_first_scene_does_not_undo_the_others(self):
        made = replace(cat(), looks=(SHOTS[0].action,))
        others = [made_path(made, shot, self.folder) for shot in SHOTS[1:]]
        self.assertEqual(others, [made_path(cat(), shot, self.folder) for shot in SHOTS[1:]], "見本が同じなら、同じ名前です。")
        for shots in ((replace(SHOTS[0], action="黒猫が走る"), *SHOTS[1:]), SHOTS[1:], SHOTS[::-1]):
            self.assertEqual([made_path(replace(made, shots=shots), shot, self.folder) for shot in SHOTS[1:]], others)

    def test_the_sample_is_kept_while_a_scene_made_with_it_is_there(self):
        made, first, dog = cat(), SHOTS[0].action, "白い犬が走る"
        self.assertEqual(settled_looks(made, self.folder), (first,))
        frozen = replace(made, looks=(first,), shots=(replace(SHOTS[0], action=dog), *SHOTS[1:]))
        self.assertEqual(settled_looks(frozen, self.folder), (dog, first), "その見本で作った映像が無ければ、今の 1 つ目の場面を見本にします。")
        self.write(made_path(frozen, SHOTS[2], self.folder).name)
        self.assertEqual(settled_looks(frozen, self.folder), (first,))
        self.assertEqual(settled_looks(replace(frozen, style="水彩画"), self.folder)[0], dog, "画風を替えると、どの場面も作り直します。")
        self.assertEqual(settled_looks(replace(made, shots=()), self.folder), ())
        many = replace(made, looks=tuple(f"猫が跳ねる{n}" for n in range(50)))
        self.assertEqual(settled_looks(many, self.folder)[:2], (first, "猫が跳ねる0"))
        self.assertLess(len(settled_looks(many, self.folder)), 30, "直すたびに、脚本のファイルと、映像を探す手間を増やしません。")

    def test_the_sample_is_calculated_once_while_the_fine_scenes_are_drawn(self):
        """「きれいな絵」の短編は、見本の数値を 1 か所に置いて使い回す。1 場面だけを描くときは、置かない。"""
        from moviemaker import ai_movie
        places = []

        def drawn(made, shot, folder, check, progress):
            places.append(ai_movie._sample_at.get())
            if len(places) == len(made.shots):
                raise ValueError("ここまで")
            return Path(folder) / "a.mp4"
        for made, kept in ((cat(engine="fine"), True), (cat(engine="wan14i"), True),
                           (replace(cat(engine="wan14i"), reference="猫.png"), False), (replace(cat(engine="fine"), shots=SHOTS[:1]), False)):
            with self.subTest(made.engine, scenes=len(made.shots)), patch.object(story, "visual", drawn), patch.object(story, "worker"):
                places.clear()
                with self.assertRaisesRegex(ValueError, "ここまで"):
                    story.produce(made, self.folder, lambda: None, lambda _text: None)
                self.assertEqual([place is not None for place in places], [kept] * len(made.shots))
                self.assertEqual(len(set(places)), 1)
                self.assertFalse(kept and places[0].parent.exists())
        self.assertIsNone(ai_movie._sample_at.get())

    def test_a_scene_made_with_the_sample_before_is_still_found(self):
        """1 つ目の場面だけを作って、書き直して、また作ると、見本が替わる。「元に戻す」で、前の映像に戻れる。"""
        made = replace(cat(), looks=("白い犬が走る", SHOTS[0].action))
        now = made_path(made, SHOTS[1], self.folder)
        before = self.write(made_path(cat(), SHOTS[1], self.folder).name)
        self.assertNotEqual(now, before)
        self.assertEqual(visual_path(made, SHOTS[1], self.folder), before)
        self.assertEqual(made_before(made, self.folder), [], "前の版で作った物ではありません。")
        self.write(now.name)
        self.assertEqual(visual_path(made, SHOTS[1], self.folder), now)

    def test_the_sample_is_saved_where_older_versions_can_still_open_the_file(self):
        path = self.folder / "猫.story.json"
        made = replace(cat(), looks=("黒猫が路地裏を歩く", "白い犬が走る"), shots=SHOTS[1:])
        made.save(path)
        data = json.loads(path.read_text(encoding="utf8"))
        self.assertNotIn("looks", data)
        self.assertEqual(data["output"], {"looks": ["黒猫が路地裏を歩く", "白い犬が走る"]})
        self.assertEqual(Story.load(path), made)
        cat().save(path)
        self.assertNotIn("output", json.loads(path.read_text(encoding="utf8")))
        self.assertEqual(Story.load(path), cat())
        for broken in ({"looks": 3}, {"looks": None}, {"looks": "黒猫"}, {"looks": [3, None, ""]}, [], "x"):
            path.write_text(json.dumps({**data, "output": broken}, ensure_ascii=False), encoding="utf8")
            self.assertEqual(Story.load(path).looks, (), broken)

    def test_fixing_the_sample_does_not_make_the_movie_look_changed(self):
        made = cat()
        self.assertEqual(content(made), content(replace(made, looks=(SHOTS[0].action,))))

    def test_cleaning_up_knows_the_scenes(self):
        made = replace(cat(), looks=("黒猫が路地裏を歩く",), shots=SHOTS[1:])
        made.save(self.folder / "猫.story.json")
        names = {made_path(made, shot, self.folder).name for shot in made.shots}
        self.assertLessEqual(names, cleanup._wanted(self.folder))


class ViewTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = create_application()

    def setUp(self):
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        for blocked in (patch("moviemaker.story_view.QMessageBox.question", side_effect=AssertionError("窓が開きました")),
                        patch.object(StoryView, "setup_offered", return_value=False), patch.object(StoryView, "check_picture"),
                        patch.object(StoryView, "refresh_boards")):
            self.enterContext(blocked)
        self.editor = Editor(QSettings(str(self.folder / "ui.ini"), QSettings.Format.IniFormat))
        self.addCleanup(self.editor.deleteLater)
        self.view = self.window()
        self.path = self.folder / "猫.story.json"
        cat().save(self.path)
        self.view.open_file(str(self.path))
        self.drawn = []

    def window(self):
        view = StoryView(self.editor)
        self.addCleanup(lambda: (setattr(view, "saved", view.snapshot()), view.reject()))
        return view

    def wait(self):
        until = time.monotonic() + 20
        while self.view.job and time.monotonic() < until:
            self.app.processEvents()
            time.sleep(.005)
        self.assertIsNone(self.view.job)

    def make(self, at, label="この場面を生成"):
        """場面 at を作る。描いた依頼の、脚本を返す。"""
        def work(made, folder, check, progress, selected=None, ready=None):
            self.drawn.append(made)
            path = visual_path(made, made.shots[selected], folder)
            path.parent.mkdir(exist_ok=True)
            path.write_bytes(b"video")
            return path
        self.view.table.setCurrentCell(at, 1)
        button = next(each for each in self.view.findChildren(QPushButton) if each.text() == label)
        with patch("moviemaker.story_view.produce", work):
            button.click()
            self.wait()
        return self.drawn[-1]

    def ready(self):
        return [self.view.location(i).is_file() for i in range(len(self.view.sources))]

    def test_the_sample_stays_when_the_first_scene_is_rewritten(self):
        for at in range(3):
            self.assertEqual(sample_of(self.make(at))[0], "黒猫が路地裏を歩く。黒猫。雨の降る東京、アニメ調")
        self.view.table.item(0, 1).setText("黒猫が走る")
        self.assertEqual(self.ready(), [False, True, True], "書き直した場面だけを、作り直します。")
        made = self.make(0)
        self.assertEqual(made.shots[0].action, "黒猫が走る")
        self.assertEqual(sample_of(made)[0], "黒猫が路地裏を歩く。黒猫。雨の降る東京、アニメ調", "ほかの場面と、人と場所がそろいます。")
        self.assertEqual(self.ready(), [True] * 3)

    def test_the_sample_survives_closing_the_file(self):
        for at in range(3):
            self.make(at)
        self.view.table.item(0, 1).setText("黒猫が走る")
        self.assertTrue(self.view.save())
        again = self.window()
        again.open_file(str(self.path))
        self.assertEqual([again.location(i).is_file() for i in range(3)], [False, True, True])

    def test_trying_the_first_scene_again_and_again_changes_the_sample(self):
        """ほかの場面を作る前に 1 つ目の場面を書き直したら、見本も替える。やめた絵の人や場所を、残りの場面に持ち込まない。"""
        self.make(0)
        before = self.view.location(0)
        self.view.table.item(0, 1).setText("白い犬が走る")
        self.assertEqual(sample_of(self.make(0))[0].split("。")[0], "白い犬が走る")
        self.assertEqual(sample_of(self.make(1))[0].split("。")[0], "白い犬が走る")
        self.view.undo()
        self.assertEqual(self.view.location(0), before)
        self.assertEqual(self.ready()[:2], [True, True])

    def test_opening_and_closing_does_not_ask_to_save(self):
        self.assertEqual(self.view.saved, self.view.snapshot())
        self.make(0)
        self.assertEqual(self.view.saved, self.view.snapshot())

    def test_a_removed_first_scene_leaves_the_others(self):
        for at in range(3):
            self.make(at)
        self.view.table.setCurrentCell(0, 1)
        self.view.delete()
        self.assertEqual(self.ready(), [True, True])
        self.view.undo()
        self.assertEqual(self.ready(), [True] * 3)

    def test_a_new_script_has_a_sample_of_its_own(self):
        self.make(0)
        with patch("moviemaker.story_view.write_plan", return_value=[Shot("白い犬が走る"), Shot("白い犬が眠る")]), \
                patch("moviemaker.story_view.QMessageBox.question", return_value=QMessageBox.StandardButton.Yes):
            self.view.plan()
            self.wait()
        self.assertEqual(sample_of(self.view.snapshot())[0].split("。")[0], "白い犬が走る")
        self.view.undo()
        self.assertEqual(sample_of(self.view.snapshot())[0].split("。")[0], "黒猫が路地裏を歩く")
        self.assertEqual(self.ready(), [True, False, False])


if __name__ == "__main__":
    unittest.main()
