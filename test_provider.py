import unittest

from moviemaker.frames import color_centroid, solid
from moviemaker.provider import ProceduralProvider

RED = (220, 40, 40)


class ProceduralProviderTest(unittest.TestCase):
    def setUp(self):
        self.provider = ProceduralProvider()

    def test_thumbnail_without_source_is_first_scene(self):
        thumb = self.provider.thumbnail("赤いボールが転がる", 96, 64, None)
        self.assertEqual((thumb.width, thumb.height), (96, 64))
        self.assertIsNotNone(color_centroid(thumb, RED))

    def test_keyframes_move_the_subject(self):
        keys = self.provider.keyframes("赤いボールが左から右へ転がる", 3, 96, 64, None)
        self.assertEqual(len(keys), 3)
        xs = [color_centroid(k, RED)[0] for k in keys]
        self.assertLess(xs[0], xs[1])
        self.assertLess(xs[1], xs[2])

    def test_right_to_left(self):
        keys = self.provider.keyframes("赤いボールが右から左へ転がる", 2, 96, 64, None)
        xs = [color_centroid(k, RED)[0] for k in keys]
        self.assertGreater(xs[0], xs[1])

    def test_source_keyframes_end_exactly_on_source(self):
        source = solid(96, 64, (200, 210, 220))
        source.set_pixel(10, 10, (1, 2, 3))
        thumb = self.provider.thumbnail("寄っていく", 96, 64, source)
        self.assertEqual(bytes(thumb.data), bytes(source.data))
        keys = self.provider.keyframes("寄っていく", 3, 96, 64, source)
        self.assertEqual(bytes(keys[-1].data), bytes(source.data))
        self.assertNotEqual(bytes(keys[0].data), bytes(source.data))

    def test_keyframes_need_two(self):
        with self.assertRaises(ValueError):
            self.provider.keyframes("x", 1, 96, 64, None)


if __name__ == "__main__":
    unittest.main()
