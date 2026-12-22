"""SD-Turbo の最初の取得の大きさを、README・「指示」タブ・モデル一覧で、同じ値にする。"""
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent

# 大きさを言う文がある所と、その文の形
PLACES = {
    "README.md": r"モデルだけで約 ([\d.]+) GB を使います",
    "moviemaker/instruction.py": r"初回は約 ([\d.]+) GB を取得します",
    "moviemaker/model_catalog.py": r"初回は日本語の翻訳モデルを含め約 ([\d.]+) GB",
}


class FirstDownloadSizeTest(unittest.TestCase):
    def test_readme_hint_and_model_list_state_the_same_size(self):
        """翻訳モデルが大きくなった版で、3 か所の値を直した。1 か所だけが前の値に戻ると、画面と文書で違う値を言う。"""
        found = {}
        for path, pattern in PLACES.items():
            sizes = re.findall(pattern, (ROOT / path).read_text(encoding="utf-8"))
            self.assertEqual(len(sizes), 1, f"{path} に、大きさの文が 1 つだけあること: {sizes}")
            found[path] = sizes[0]
        self.assertEqual(len(set(found.values())), 1, f"大きさの値がそろっていません: {found}")


if __name__ == "__main__":
    unittest.main()
