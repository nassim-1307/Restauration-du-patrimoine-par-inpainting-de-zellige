import unittest

import numpy as np
import torch

from src.learned_models import Discriminateur, Generateur, PixelCNN, VQVAE, sample_logits
from src.project_core import hamming_distance, phash


class LearnedModelsTests(unittest.TestCase):
    def test_generator_and_discriminator_shapes(self):
        g = Generateur(c=16)
        d = Discriminateur(c=16)
        x = torch.randn(2, 3, 128, 128)
        m = torch.zeros(2, 1, 128, 128)
        m[:, :, 32:64, 32:64] = 1.0
        out = g(x * (1 - m), m)
        self.assertEqual(tuple(out.shape), (2, 3, 128, 128))
        self.assertTrue((out >= -1.0).all() and (out <= 1.0).all())
        logits = d(out, m)
        self.assertEqual(logits.shape[0], 2)
        self.assertEqual(logits.shape[1], 1)

    def test_vqvae_and_pixelcnn_forward(self):
        vq = VQVAE(K=32, D=8, channels=32)
        x = torch.randn(2, 3, 64, 64)
        rec, loss, idx = vq(x)
        self.assertEqual(tuple(rec.shape), (2, 3, 64, 64))
        self.assertEqual(tuple(idx.shape), (2, 16, 16))
        self.assertGreaterEqual(float(loss.item()), 0.0)

        pcnn = PixelCNN(K=32, channels=16, n_layers=2)
        logits = pcnn(idx)
        self.assertEqual(tuple(logits.shape), (2, 32, 16, 16))

    def test_sample_logits_respects_top_k_and_greedy(self):
        logits = torch.tensor([[0.0, 10.0, -5.0, 9.0]])
        greedy = sample_logits(logits, temperature=0.0)
        self.assertEqual(int(greedy.item()), 1)
        sampled = sample_logits(logits, temperature=1.0, top_k=2)
        self.assertIn(int(sampled.item()), {1, 3})

    def test_phash_identical_images_have_zero_distance(self):
        img = np.zeros((64, 64, 3), dtype=np.uint8)
        img[10:40, 20:50] = [200, 100, 50]
        h1 = phash(img)
        h2 = phash(img.copy())
        self.assertEqual(hamming_distance(h1, h2), 0)


if __name__ == "__main__":
    unittest.main()
