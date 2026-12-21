import re
import unittest
from pathlib import Path


class ReferenceVideoMessageTest(unittest.TestCase):
    """CPU の VACE 経路で利用者に見える文が英語のまま残らないことを確かめる。"""

    def test_user_facing_messages_are_japanese(self):
        source = Path(__file__).with_name("moviemaker").joinpath("reference_video.py").read_text(encoding="utf-8")
        shown = re.findall(r'(?:RuntimeError|ValueError)\(f?"([^"]+)"\)|progress\(f?"([^"]+)"\)', source)
        texts = [a or b for a, b in shown]
        self.assertGreaterEqual(len(texts), 4)
        for text in texts:
            self.assertRegex(text, r"[ぁ-んァ-ン一-龥]", text)


if __name__ == "__main__":
    unittest.main()
