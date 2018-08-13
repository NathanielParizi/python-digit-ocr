import unittest

import numpy as np
from PIL import Image, ImageOps

from ocr import prepare, train


class DigitTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model, cls.x, cls.y = train()

    def test_classifier(self):
        self.assertEqual(self.model.n_layers_, 3)
        self.assertEqual(self.x.shape, (360, 64))
        self.assertGreater(self.model.score(self.x, self.y), 0.95)

    def test_image_pipeline(self):
        images = [Image.fromarray((row.reshape(8, 8) * 255).astype('uint8'))
                  for row in self.x]
        features = np.vstack([prepare(image) for image in images])
        self.assertGreater(self.model.score(features, self.y), 0.75)
        np.testing.assert_allclose(prepare(images[0]), prepare(ImageOps.invert(images[0])))

    def test_blank(self):
        for color in (0, 255):
            with self.assertRaises(ValueError):
                prepare(Image.new("L", (32, 32), color))
