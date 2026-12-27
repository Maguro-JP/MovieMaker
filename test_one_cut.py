"""1 回の動画に入りきらない場面を頼まれたことを、作り始めるときに伝え、短編へ進めること。"""
import unittest
from unittest.mock import patch

import test_fine_choice
from moviemaker import one_cut
from moviemaker.story_view import StoryView


class ScenesTest(unittest.TestCase):
    def test_scenes_that_follow_each_other(self):
        for text, count in (("侍が歩く。敵が現れて戦う。最後に夕日へ歩いていく", 3), ("少女が森を歩き、続いて川を渡り、やがて城に着く", 3),
                            ("犬が走って、跳んで、泳ぐ", 3), ("朝起きて、顔を洗って、学校へ走って、友達と踊る", 4), ("少女がドアを開けて、部屋に入り、椅子に座る", 3),
                            ("男が駅で電車を待つ。翌朝、海辺で目を覚ます", 2),
                            ("猫が眠っている。場面が変わって、雪の街を車が走る", 2), ("A dog runs, then jumps over a fence, finally swims", 3),
                            ("a man walks. The next day he flies to Paris", 2)):
            with self.subTest(text):
                self.assertEqual(one_cut.scenes(text)[0], count)
                self.assertIn(f"場面が {count} つ", one_cut.note(text, "wan", 5))

    def test_one_picture_is_not_warned(self):
        for text in ("草原を走る犬 8秒", "最後に残った一枚の葉", "次の日の朝の海", "10年後の東京の街並み", "歩きながら歌う女性、踊りながら笑う子ども",
                     "桜の下を歩く人、走る子ども、踊る犬", "窓辺に座って、外を見て、微笑む女性", "椅子に座っている猫、家に帰る犬、海に行く人", "犬が走り、鳥が飛び、魚が泳ぐ", "「翌朝」という本を読む少女"):
            for engine in ("wan", "turbo"):
                with self.subTest(text, engine=engine):
                    self.assertEqual(one_cut.note(text, engine, 5), "")

    def test_two_acts_fit_a_moving_model_but_not_one_picture(self):
        text = "少女が歩く。その後、振り向いて微笑む"
        self.assertEqual(one_cut.note(text, "wan", 5), "")
        self.assertIn("1 枚の絵", one_cut.note(text, "turbo", 5))


class EditorTest(test_fine_choice.EditorCase):
    TEXT = "侍が歩く。敵が現れて戦う。最後に夕日へ歩いていく 4秒"  # 場面ごとに分けられない短さを、自分で書いた

    def test_the_start_tells_and_offers_a_short_film(self):
        editor = self.editor()
        req = self.send(editor, self.TEXT)
        self.assertIn("場面が 3 つ", editor.conversation.entries[-1]["content"])
        self.assertFalse(editor.story_button.isHidden())
        opened = []

        def look(dialog):
            opened.append((dialog.brief.toPlainText(), dialog.duration.value()))
        with patch.object(StoryView, "exec", look):
            editor.story_button.click()
        self.assertEqual(opened, [(req.prompt, 15)])
        editor._instruction_job.stop.assert_called_once()  # 短編の作成と、同時に動かさない
        editor._instruction_job = None
        self.send(editor, "草原を走る犬 8秒")
        self.assertTrue(editor.story_button.isHidden())

    def test_scenes_are_made_and_joined_without_asking(self):
        editor = self.editor()
        self.send(editor, "侍が歩く。敵が現れて戦う。最後に夕日へ歩いていく")
        told = editor.conversation.entries[-1]["content"]
        self.assertIn("3 場面に分けて", told)
        self.assertIn("12秒", told)
        self.assertTrue(editor.story_button.isHidden())

    def test_the_other_entries_open_an_empty_short_film(self):
        editor = self.editor()
        opened = []
        with patch.object(StoryView, "exec", lambda dialog: opened.append(dialog.brief.toPlainText())):
            editor.story_action.trigger()
            editor.start_story.click()
        self.assertEqual(opened, ["", ""])


if __name__ == "__main__":
    unittest.main()
