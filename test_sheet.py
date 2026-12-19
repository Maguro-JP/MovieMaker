import tempfile
import unittest
from pathlib import Path
from PySide6.QtGui import QImage
from PySide6.QtCore import Qt
from moviemaker.sheet import split_sheet,foot_anchor


class SheetTests(unittest.TestCase):
    def test_registration(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            src = folder/"cells.png"
            image = QImage(160,160,QImage.Format_RGB32)
            image.fill(Qt.white)
            for i in range(4):
                for x in range(30+i,46+i):
                    for y in range(65,74+i):
                        image.setPixelColor(80*(i%2)+x,80*(i//2)+y,Qt.black)
            self.assertTrue(image.save(str(src)))
            paths = split_sheet(src,2,2,folder/"keys",True)
            self.assertEqual(len(paths),4)
            self.assertEqual({foot_anchor(QImage(p)) for p in paths},{(37,73)})
            with self.assertRaises(ValueError):
                split_sheet(src,1,1,folder/"bad",True)
            with self.assertRaises(FileExistsError):
                split_sheet(src,2,2,folder/"keys",True)
