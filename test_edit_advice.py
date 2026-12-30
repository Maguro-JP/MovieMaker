"""機能が無くて掛けられない編集の頼みに、できないことと、代わりの送り方を返す。"""
import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import re
import unittest
from pathlib import Path

from moviemaker import edit_advice, scene_redo
from moviemaker.chat_commands import edit_reading

ASKED = {
    "ナレーションを入れて": "録音した声", "手ブレを直して": "手ブレ", "画質上げて": "1080p", "字幕のフォントを変えて": "書体", "字幕を縁取りして": "書体",
    "ロゴを右下に入れて": "重ねる", "2番と3番の間に別の動画を入れて": "素材を追加", "顔を隠して": "一部だけ", "人物だけ残して背景を消して": "背景",
    "ループするようにして": "末尾から先頭", "場面の間に黒い画面を入れて": "フェード", "いらないところ省いて": "番号か秒", "もっと短くまとめて": "番号か秒",
    "音がこもってる": "音の質", "テンポよくして": "1.25倍速", "朝の雰囲気": "時間帯", "かっこよくして": "コントラスト", "もっと感動的にして": "0.8倍速",
    "最後ぶつ切りになってる": "フェードアウト", "最後に余韻がほしい": "黒い画面", "順番をランダムにして": "番号", "3秒ごとに切って": "1 つずつ",
    "全部の場面に字幕を付けて": "番号と一緒に", "2番を止めて": "2秒止めて", "2番を3秒に伸ばして": "ゆっくり",
    "後ろの2つを入れ替えて": "番号", "最初のとこ長すぎ": "秒で", "1番目を短く、2番目を長く": "秒で", "2番目がいまいち": "作り直して", "3番と4番くっつけて": "1 本に",
    "つなぎ目が不自然": "ふわっと", "静止画にして": "絵を3秒止めて", "音楽だんだん小さくして": "フェードアウト",
    "一番盛り上がるところだけ使って": "番号か秒", "ファイルを小さくして": "720p", "YouTubeに上げたい": "投稿する機能", "この動画をインスタ用にして": "正方形",
}


class AdviceTests(unittest.TestCase):
    def test_what_cannot_be_done_is_told_with_another_way(self):
        for text, part in ASKED.items():
            with self.subTest(text):
                told = edit_advice.advice(text)
                self.assertIn(part, told)
                self.assertTrue(told.endswith("何も変更していません。"))

    def test_the_offered_words_are_read_as_an_edit(self):
        offered = {said for _, told in edit_advice._ADVICE for said in re.findall("「((?:[^「」]|「[^「」]*」)*て)」", told)}
        self.assertGreater(len(offered), 10)
        for said in sorted(offered):
            with self.subTest(said):
                self.assertTrue(edit_reading(said) or scene_redo.asked(said, 3))

    def test_the_named_buttons_are_on_the_screen(self):
        shown = Path("moviemaker/studio.py").read_text(encoding="utf-8")
        for name in ("＋ 素材を追加", "音楽を選ぶ…", "末尾から先頭へ戻る動画を生成", "BGM", "AI で生成"):
            with self.subTest(name):
                self.assertIn(name, shown)
                self.assertTrue(any(f"「{name}」" in told for _, told in edit_advice._ADVICE))

    def test_what_can_be_done_and_long_text_get_no_advice(self):
        for text in ("明るくして", "2番を消して", "字幕を大きくして", "字幕「ロゴを入れて」を入れて", "もう少しメリハリつけて", "", "手ブレ"*200):
            with self.subTest(text[:20]):
                self.assertEqual(edit_advice.advice(text), "")


if __name__ == "__main__":
    unittest.main()
