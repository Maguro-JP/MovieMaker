"""AI 作画の最初の取得の大きさを、README・「指示」タブ・モデル一覧で、同じ値にする。"""
import re
import unittest
from pathlib import Path

from moviemaker import fine_model_store
from moviemaker.model_catalog import ENTRIES

ROOT = Path(__file__).resolve().parent


class FirstDownloadSizeTest(unittest.TestCase):
    def test_readme_hint_and_model_list_state_the_same_size(self):
        """1 か所だけが前の値に残ると、画面と文書で違う値を言う。画面の値は、取得する物の一覧から計算する。"""
        real = f"{fine_model_store.TOTAL_BYTES / 1e9:.1f}"
        sizes = re.findall(r"モデルだけで約 ([\d.]+) GB を使います", (ROOT / "README.md").read_text(encoding="utf-8"))
        self.assertEqual(sizes, [real])
        entry = next(entry for entry in ENTRIES if entry.model_id == "fine-picture")
        self.assertEqual(entry.size, fine_model_store.TOTAL_BYTES)
        self.assertIn("fine_model_store.TOTAL_BYTES / 1e9:.1f", (ROOT / "moviemaker/instruction.py").read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
