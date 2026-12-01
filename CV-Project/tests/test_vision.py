import unittest

import cv2
import numpy as np

from vision import extract_features, preprocess_image, segment_image


class VisionTests(unittest.TestCase):
    def setUp(self):
        self.image = np.zeros((160, 240, 3), dtype=np.uint8)
        self.image[30:130, 50:190] = (30, 140, 230)

    def test_preprocessing_resizes_wide_images_and_returns_grayscale(self):
        resized, gray, enhanced = preprocess_image(self.image, max_width=120)

        self.assertEqual(resized.shape, (80, 120, 3))
        self.assertEqual(gray.shape, (80, 120))
        self.assertEqual(enhanced.shape, (80, 120, 3))
        self.assertEqual(gray.dtype, np.uint8)

    def test_segmentation_preserves_dimensions(self):
        segmented = segment_image(self.image, clusters=3)

        self.assertEqual(segmented.shape, self.image.shape)
        self.assertEqual(segmented.dtype, np.uint8)

    def test_feature_extraction_returns_hog_and_keypoint_visualization(self):
        gray = cv2.cvtColor(self.image, cv2.COLOR_BGR2GRAY)

        descriptor, keypoint_count, keypoint_image = extract_features(gray)

        self.assertEqual(descriptor.shape, (3780,))
        self.assertTrue(np.isfinite(descriptor).all())
        self.assertGreater(float(np.linalg.norm(descriptor)), 0.0)
        self.assertGreaterEqual(keypoint_count, 0)
        self.assertEqual(keypoint_image.shape, self.image.shape)


if __name__ == "__main__":
    unittest.main()
