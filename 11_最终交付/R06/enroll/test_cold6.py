"""CPU-only checks; no dataset required."""
from pathlib import Path
import tempfile
import unittest
import numpy as np
import torch
from torch.nn import functional as F
from cold6 import FORMAT, weights, read_sidecar, groups
from register6 import crop, exclusive_save


class TestCold(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(611)
        self.keys = F.normalize(torch.randn(2, 7, 3, 2048), dim=-1)
        self.x = torch.zeros(14, 2048)

    def test_batch_isolation(self):
        self.x[1:4] = self.keys[0, 0]
        self.x[9:12] = self.keys[1, 1]
        ids = torch.arange(14) // 7
        w = weights(self.x, ids, self.keys)
        self.assertTrue((w[:7, 1] == 0).all() and (w[7:, 0] == 0).all())
        self.assertTrue(torch.allclose(w[:7], weights(self.x[:7], ids[:7], self.keys)))
        self.assertGreater(float(w[2, 0].sum()), .99)
        mask = torch.ones(2, 56)
        self.assertTrue(torch.equal(groups(mask, 14), ids))

    def test_no_wrap_or_reversal(self):
        self.x[[-1, 0, 1]] = self.keys[0, 0]
        self.assertEqual(float(weights(self.x, torch.zeros(14), self.keys).max()), 0.)
        self.x.zero_()
        self.x[3:6] = self.keys[1, 0].flip(0)
        self.assertEqual(float(weights(self.x, torch.zeros(14), self.keys).max()), 0.)

    def test_rival_abstention(self):
        self.keys[0, 4] = self.keys[0, 0]
        self.x[2:5] = self.keys[0, 0]
        self.assertEqual(float(weights(self.x, torch.zeros(14), self.keys).max()), 0.)

    def test_wave(self):
        word = np.ones(6400, np.float32)
        wave = np.concatenate([word, np.zeros_like(word), word])
        self.assertRaises(ValueError, crop, wave)
        self.assertRaises(ValueError, crop, np.zeros_like(word))
        self.assertEqual(crop(wave, first=True)[1], (0, 6400))

    def test_checkpoint(self):
        state = dict(format=FORMAT, source_sha256="source", branch_sha256="abc",
                     keys=self.keys[0], value=torch.zeros(3, 2048))
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent) as temp:
            path = Path(temp) / "new.pt"
            exclusive_save(state, path)
            self.assertRaises(FileExistsError, exclusive_save, state, path)
            self.assertRaises(ValueError, read_sidecar, path, "xyz")
            state["value"][0, 0] = float("nan")
            self.assertRaises(ValueError, exclusive_save, state, Path(temp) / "bad.pt")
            self.assertEqual(len(list(Path(temp).iterdir())), 1)


if __name__ == "__main__":
    torch.set_num_threads(2)
    unittest.main()
