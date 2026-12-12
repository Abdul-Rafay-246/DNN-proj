import unittest

import cv2
import numpy as np

from src.baselines import farneback_midpoint


class OpticalFlowBaselineTests(unittest.TestCase):
    def test_static_frame_preserved_with_numerical_tolerance(self):
        image = np.random.default_rng(0).integers(0, 256, (64, 96, 3), dtype=np.uint8)
        pred = farneback_midpoint(image, image)
        # Estimated flow can be slightly nonzero even for identical endpoints.
        self.assertLess(np.abs(pred.astype(float) - image.astype(float)).mean(), .5)

    def test_known_translation_beats_crossfade(self):
        source = np.random.default_rng(1).integers(0, 256, (96, 128, 3), dtype=np.uint8)
        source = cv2.GaussianBlur(source, (5, 5), 1)
        def shift(dx):
            return cv2.warpAffine(source, np.float32([[1, 0, dx], [0, 1, 0]]), (128, 96), borderMode=cv2.BORDER_REFLECT_101)
        left, truth, right = source, shift(3), shift(6)
        pred = farneback_midpoint(left, right)
        average = (left.astype(float) + right.astype(float)) / 2
        region = (slice(16, -16), slice(16, -16))
        self.assertLess(np.mean((pred[region].astype(float) - truth[region]) ** 2),
                        np.mean((average[region] - truth[region]) ** 2))
        self.assertEqual(pred.dtype, np.uint8)
        self.assertEqual(pred.shape, source.shape)


if __name__ == "__main__":
    unittest.main()
