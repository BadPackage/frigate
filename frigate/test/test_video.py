import unittest

from frigate.util.image import intersection, transliterate_to_latin


class TestText(unittest.TestCase):
    def test_transliterate_to_latin(self):
        self.assertEqual(transliterate_to_latin("frégate"), "fregate")
        self.assertEqual(transliterate_to_latin("utilité"), "utilite")
        self.assertEqual(transliterate_to_latin("imágé"), "image")


class TestObjectBoundingBoxes(unittest.TestCase):
    def test_box_intersection(self):
        box_a = [2012, 191, 2031, 205]
        box_b = [887, 92, 985, 151]
        box_c = [899, 128, 1080, 175]

        assert intersection(box_a, box_b) == None
        assert intersection(box_b, box_c) == (899, 128, 985, 151)
