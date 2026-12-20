import unittest

import numpy as np

from src.inpainting import create_mask, evaluate_candidate, inpaint_candidates


class InpaintingTests(unittest.TestCase):
    def setUp(self):
        self.image = np.full((64, 64, 3), 127, dtype=np.uint8)
        self.image[16:48, 16:48] = [180, 90, 30]
        self.mask = create_mask("central", 0.2, 64, 64)

    def test_square_masks_approximate_requested_area(self):
        mask = create_mask("square", 0.2, 128, 128, position_x=0, position_y=1)
        self.assertAlmostEqual(float(mask.mean()), 0.2, delta=0.02)
        self.assertTrue(mask[:, :10].any())
        self.assertTrue(mask[-10:].any())

    def test_irregular_mask_is_reproducible_and_nonempty(self):
        first = create_mask("irregular", 0.2, 64, 64, seed=13)
        second = create_mask("irregular", 0.2, 64, 64, seed=13)
        np.testing.assert_array_equal(first, second)
        self.assertGreater(float(first.mean()), 0.05)
        self.assertLess(float(first.mean()), 0.45)

    def test_four_candidates_preserve_known_pixels(self):
        candidates = inpaint_candidates(self.image, self.mask)
        self.assertEqual(len(candidates), 4)
        for candidate in candidates.values():
            np.testing.assert_array_equal(candidate[~self.mask], self.image[~self.mask])
            self.assertEqual(candidate.dtype, np.uint8)

    def test_perfect_candidate_has_perfect_scores(self):
        scores = evaluate_candidate(self.image, self.image.copy(), self.mask)
        self.assertEqual(scores["PSNR zone manquante (dB)"], 100.0)
        self.assertEqual(scores["PSNR global (dB)"], 100.0)
        self.assertAlmostEqual(scores["SSIM global"], 1.0)

    def test_invalid_mask_shape_is_reported(self):
        with self.assertRaises(ValueError):
            inpaint_candidates(self.image, np.zeros((32, 32), dtype=bool))


if __name__ == "__main__":
    unittest.main()
